# Hello Kiln

The smallest [kiln](https://github.com/katasec/kiln) example: build an agent for
each provider, ask a question, and call a tool.

## Run locally, no API key

Kiln needs no local-model provider: [goinfer](https://goinfer.dev) serves an
OpenAI-compatible API, so `provider/openai` talks to it with only a base URL
change.

```bash
goinfer-serve --model hf:unsloth/Qwen3.5-0.8B-GGUF:q4_k_m
```

```bash
go run .
```

The model is fetched from Hugging Face on first use (~508 MiB) and cached.
Override the defaults with `GOINFER_BASE_URL` and `GOINFER_MODEL`.

A small model will call a registered tool even on prompts that do not need one,
so the local chat agent is built with no tools and the local tool agent with
them. The cloud agents do not need that split.

## Run against the cloud providers

Each one runs only when its key is set, so any subset works:

```bash
export OPENAI_API_KEY=sk-...
export XAI_API_KEY=xai-...
export ANTHROPIC_API_KEY=sk-ant-...
go run .
```

Providers without a key are skipped, and a provider that fails is reported
without ending the run.

## What this shows

- `kiln.Config` as the agent setup point, one agent per provider
- `provider/openai`, `provider/xai` and `provider/anthropic`
- `openai.WithBaseURL()` pointing the OpenAI provider at a local GGUF model
- `xai.WithWebSearch()` plus `provider.LastCitations()` for sourced answers
- `tool.Func[In, Out]` registering a typed Go function the model can call
- `agent.Ask(ctx, prompt)` for the common path, and `resp.LastText()` for the answer
- `resp.Usage` for per-call token counts

The `add` tool prints when it runs, so a real tool call is visible rather than
inferred from the answer:

```
[Local Tools]
  -> tool add(21, 21) invoked
21 + 21 = 42
```
