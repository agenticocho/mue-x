# LLM-DNA: Local llama-server / OpenAI-compatible adapter

`local_adapter.py` wires a **local** OpenAI-compatible endpoint (e.g.
`llama-server`) into MUE-X's `llm_call` seam so real, LLM-guided gene rewrites
can run without any cloud API or new dependency. Stdlib only (`urllib`, `json`,
`os`).

If no endpoint is configured, MUE-X stays in **AST-only / model-free** standalone
mode — nothing changes.

## Topology (Bonsai-27B, no drafter)

Bonsai-27B is the **sole** model — there is no draft/speculative model.

```bash
llama-server -m <bonsai-27b-1bit.gguf> --host 127.0.0.1 --port 8080
```

## Environment

```bash
export MUE_BASE_URL=http://127.0.0.1:8080/v1
export MUE_MODEL=bonsai-27b
export MUE_API_KEY=            # empty for localhost; sent as Bearer only if set
export MUE_TIMEOUT=120         # seconds (optional)
export MUE_TEMPERATURE=0.4     # optional
export MUE_MAX_TOKENS=4096     # optional
```

`llm_call_from_config()` returns `None` when neither `MUE_BASE_URL` nor
`MUE_MODEL` is set, so leaving these unset keeps AST-only mode intact.

## Behavior / contract

- POSTs `chat/completions` with
  `{model, messages, temperature, max_tokens}` and, in JSON mode,
  `response_format={"type":"json_object"}`.
- Returns a **dict**. The pipeline reads `modified_source` / `reasoning` /
  `confidence` (rewrites) and `strengths` / `weaknesses` / ... (self-critique).
- **Malformed / truncated / adversarial output → `{}`**, which the
  self-modification pipeline treats as a failed rewrite and **automatically
  rolls back** (no mutation applied). The adapter **never raises** into the
  pipeline — HTTP errors, timeouts, connection failures, and bad JSON all
  return `{}`.
- If `response_format` JSON mode is unreliable on a given quant, the adapter
  falls back to extracting the first balanced `{...}` block from the content.
- **Tool-calling / structured-output are NOT required** — only
  `chat/completions` plus best-effort JSON.

## Tests

`mue/test_local_adapter.py` — no network; `urllib.request.urlopen` is
monkeypatched. Run directly:

```bash
python mue/test_local_adapter.py
```
