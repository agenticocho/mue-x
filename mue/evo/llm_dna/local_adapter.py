"""Local LLM adapter for OpenAI-compatible endpoints (e.g. llama-server).

Wires a local llama-server (serving a 1-bit Bonsai-27B GGUF, no drafter) into
MUE-X's `llm_call` seam. Stdlib-only.

Config (env vars, all optional — endpoint may not require a key for localhost):
  MUE_BASE_URL  default http://127.0.0.1:8080/v1
  MUE_MODEL     default "bonsai-27b"
  MUE_API_KEY   default "" (sent as Bearer only if non-empty)
  MUE_TIMEOUT   default 120
  MUE_TEMPERATURE default 0.4
  MUE_MAX_TOKENS  default 4096

The adapter returns a DICT (not a raw string), because the pipeline expects
parsed JSON: `_stage_llm_rewrite` reads response["modified_source"],
response.get("reasoning"), response.get("confidence"); `self_critique` reads
keys like "strengths"/"weaknesses". So the adapter asks the model for JSON and
parses it; on malformed/truncated/adversarial output it returns {} (which the
pipeline treats as a failed rewrite -> automatic rollback). Never raises into
the pipeline.
"""

import json
import os
import urllib.error
import urllib.request

__all__ = ["make_llm_call", "llm_call_from_config"]


def _extract_json_block(text: str) -> dict:
    """Best-effort extraction of the first balanced {...} JSON object from text.

    Returns {} if nothing parseable is found. Never raises.
    """
    if not text:
        return {}
    # Fast path: whole string is JSON.
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        pass
    # Slow path: scan for a balanced brace block and try to parse it.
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
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except (ValueError, TypeError):
                        break
        start = text.find("{", start + 1)
    return {}


def make_llm_call(base_url: str, model: str, api_key: str = "", timeout: int = 120,
                  temperature: float = 0.4, max_tokens: int = 4096) -> callable:
    """Build an `llm_call` callable bound to an OpenAI-compatible endpoint.

    Returns llm_call(prompt, system=None, json_mode=False) -> dict.
    On any failure (HTTP error, timeout, malformed/truncated output) the returned
    callable returns {} and never raises — so the pipeline rolls back cleanly.
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def llm_call(prompt: str, system: str | None = None, json_mode: bool = False) -> dict:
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


def llm_call_from_config() -> callable | None:
    """Build an `llm_call` from environment variables, or None if unconfigured.

    Returns None when neither MUE_BASE_URL nor MUE_MODEL is set, so standalone
    AST-only evolution stays model-free. Numeric env vars fall back to defaults
    if malformed. Never raises.
    """
    base_url = os.environ.get("MUE_BASE_URL")
    model = os.environ.get("MUE_MODEL")
    if not base_url and not model:
        return None

    base_url = base_url or "http://127.0.0.1:8080/v1"
    model = model or "bonsai-27b"
    api_key = os.environ.get("MUE_API_KEY", "")

    def _num(name, default, cast):
        try:
            return cast(os.environ[name])
        except (KeyError, ValueError, TypeError):
            return default

    timeout = _num("MUE_TIMEOUT", 120, int)
    temperature = _num("MUE_TEMPERATURE", 0.4, float)
    max_tokens = _num("MUE_MAX_TOKENS", 4096, int)

    return make_llm_call(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
        temperature=temperature,
        max_tokens=max_tokens,
    )
