# LLM-DNA: Generic OpenAI-compatible local adapter

`local_adapter.py` wires **any** local OpenAI-compatible endpoint (e.g.
`llama-server`, vLLM, LM Studio) into MUE-X's `llm_call` seam so real,
LLM-guided gene rewrites can run without any cloud API or new dependency.
Stdlib only (`urllib`, `json`, `os`).

**No model is bundled or downloaded.** MUE-X ships zero model weights. You pick
any model, run it behind an OpenAI-compatible server yourself, and point MUE-X at
it via env vars. The adapter is model-agnostic: no model name, prompt format, or
context size is hardcoded.

If no model is configured, MUE-X stays in **AST-only / model-free** standalone
mode — nothing changes.

## Bring your own server

Run any OpenAI-compatible server locally. Example with `llama-server`:

```bash
llama-server -m <path-to-your-model.gguf> --host 127.0.0.1 --port 8080
```

## Environment

```bash
export MUE_BASE_URL=http://127.0.0.1:8080/v1
export MUE_MODEL=<your-model-name>   # REQUIRED — no default
export MUE_API_KEY=                  # empty for localhost; sent as Bearer only if set
export MUE_TIMEOUT=120               # seconds (optional)
export MUE_MAX_TOKENS=4096           # optional
export MUE_TEMPERATURE=0.4           # optional
export MUE_REASONING_EFFORT=         # optional; pass-through for servers that support it
```

`llm_call_from_config()` returns `None` when `MUE_MODEL` is unset, so leaving it
unset keeps AST-only mode intact and never assumes a model name.

## Behavior / contract

- POSTs to `{base_url}/chat/completions` with
  `{model, messages, temperature, max_tokens}`, plus `reasoning_effort` when
  configured and `response_format={"type":"json_object"}` in JSON mode.
- **Response-shape bridge:** the endpoint returns a plain string in
  `choices[0].message.content`; the pipeline expects a **dict** with
  `modified_source` (+ optional `reasoning`/`confidence`). The adapter parses the
  string into that dict — trying whole-string JSON, then a ```` ```json ```` fenced
  block, then the first balanced `{...}` substring.
- **Malformed / truncated / adversarial output → `{}`**, which the
  self-modification pipeline treats as a failed rewrite and **automatically
  rolls back** (no mutation applied). The adapter **never raises** into the
  pipeline — HTTP errors, timeouts, connection failures, and bad JSON all
  return `{}`.
- In non-JSON mode the adapter returns `{"content": content}`.
- **Tool-calling / structured-output are NOT required** — only
  `chat/completions` plus best-effort JSON.

## Tests

`mue/test_local_adapter.py` — no network, no model, no server: every test
monkeypatches `urllib.request.urlopen`. Run directly:

```bash
python mue/test_local_adapter.py
```
