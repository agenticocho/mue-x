"""Generic local LLM adapter for OpenAI-compatible endpoints.

Wires any local OpenAI-compatible server (e.g. `llama-server`, vLLM, LM Studio)
into MUE-X's `llm_call` seam. NO model is bundled, downloaded, or hardcoded — the
user picks any model and points MUE-X at their own server. Stdlib-only
(`urllib`, `json`, `os`); no `requests`/`httpx`/`openai` dependency.

Config (env vars):
  MUE_BASE_URL        default http://127.0.0.1:8080/v1
  MUE_MODEL           REQUIRED — no default; if unset, no LLM is configured
  MUE_API_KEY         default "" (sent as Bearer only if non-empty)
  MUE_TIMEOUT         default 120 (seconds)
  MUE_MAX_TOKENS      default 4096
  MUE_TEMPERATURE     default 0.4
  MUE_REASONING_EFFORT optional pass-through for servers that support it

Response-shape bridge: a standard OpenAI-compatible endpoint returns a plain
string in `choices[0].message.content`, but the pipeline
(`LLMDNAMutator.improve_gene` / `self_critique`) expects a DICT containing
`modified_source` (+ optional `reasoning`/`confidence`). The adapter parses the
content string into that dict; on malformed/truncated/adversarial output it
returns {} (a failed rewrite → automatic rollback). It NEVER raises into the
pipeline — HTTP errors, timeouts, connection failures, and bad JSON all return {}.
"""

import json
import os
import urllib.error
import urllib.request

__all__ = ["make_llm_call", "llm_call_from_config"]


def _extract_json_block(text: str) -> dict:
    """Best-effort parse of a JSON object from model output. Never raises.

    Order: (a) whole string is JSON; (b) a ```json ...``` fenced block; (c) the
    first balanced {...} substring. Returns {} if nothing parseable is found.
    """
    if not text:
        return {}

    # (a) Fast path: whole string is JSON.
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        pass

    # (b) Fenced code block: ```json ... ``` (or a bare ``` ... ```).
    fence = "```"
    idx = text.find(fence)
    if idx != -1:
        after = text[idx + len(fence):]
        # Drop an optional language tag on the same line (e.g. "json").
        newline = after.find("\n")
        if newline != -1:
            first_line = after[:newline].strip().lower()
            candidate_body = after[newline + 1:] if first_line in ("json", "") else after
        else:
            candidate_body = after
        end = candidate_body.find(fence)
        if end != -1:
            candidate = candidate_body[:end].strip()
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, TypeError):
                pass

    # (c) Scan for a balanced brace block and try to parse it.
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except (ValueError, TypeError):
                        break
        start = text.find("{", start + 1)
    return {}


def make_llm_call(base_url: str, model: str, api_key: str = "", timeout: int = 120,
                  max_tokens: int = 4096, temperature: float = 0.4,
                  reasoning_effort=None) -> callable:
    """Build an `llm_call` callable bound to an OpenAI-compatible endpoint.

    `model` is REQUIRED — raises ValueError if empty/None (the adapter never
    guesses a model name). Returns llm_call(prompt, system=None, json_mode=False)
    -> dict. On any failure (HTTP error, timeout, malformed/truncated output) the
    returned callable returns {} and never raises — so the pipeline rolls back.
    """
    if not model:
        raise ValueError("make_llm_call requires a non-empty `model` name")

    endpoint = base_url.rstrip("/") + "/chat/completions"

    def llm_call(prompt: str, system=None, json_mode: bool = False) -> dict:
        messages = [
            {"role": "system", "content": system or ""},
            {"role": "user", "content": prompt},
        ]
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        try:
            data = json.dumps(body).encode("utf-8")
        except (TypeError, ValueError):
            return {}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                getcode = getattr(resp, "getcode", None)
                if callable(getcode):
                    code = getcode()
                    if code is not None and code != 200:
                        return {}
                raw = resp.read()
        except urllib.error.HTTPError:
            return {}
        except urllib.error.URLError:
            return {}
        except (OSError, TimeoutError):
            return {}
        except Exception:
            # Absolute backstop: never raise into the pipeline.
            return {}

        try:
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", errors="replace")
            payload = json.loads(raw)
            content = payload["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return {}

        if not isinstance(content, str):
            return {}

        if json_mode:
            parsed = _extract_json_block(content)
            return parsed if isinstance(parsed, dict) else {}
        return {"content": content}

    return llm_call


def llm_call_from_config() -> callable:
    """Build an `llm_call` from environment variables, or None if unconfigured.

    Returns None when `MUE_MODEL` is unset, so standalone AST-only evolution
    stays model-free and no model name is ever assumed. Numeric env vars fall
    back to defaults if malformed. Never raises. Never prints secrets.
    """
    model = os.environ.get("MUE_MODEL")
    if not model:
        return None

    base_url = os.environ.get("MUE_BASE_URL") or "http://127.0.0.1:8080/v1"
    api_key = os.environ.get("MUE_API_KEY", "")
    reasoning_effort = os.environ.get("MUE_REASONING_EFFORT") or None

    def _num(name, default, cast):
        try:
            return cast(os.environ[name])
        except (KeyError, ValueError, TypeError):
            return default

    timeout = _num("MUE_TIMEOUT", 120, int)
    max_tokens = _num("MUE_MAX_TOKENS", 4096, int)
    temperature = _num("MUE_TEMPERATURE", 0.4, float)

    return make_llm_call(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
