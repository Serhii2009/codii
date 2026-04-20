<div align="center">

# Codii

**Local models, full agentic coding, no subscription.**

[![PyPI version](https://img.shields.io/pypi/v/codii.svg)](https://pypi.org/project/codii/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

</div>

---

codii is a terminal-native agentic coding runtime for local open-weight models. Point it at any model exposed through Ollama, vLLM, LM Studio, or a Colab tunnel, and codii probes what that model can actually do, selects scaffolding tuned to its real capabilities, parses and repairs its tool calls at the wire level, and runs a full agentic loop that writes files, runs commands, and completes tasks — not describes them. The same autonomous behavior you get from Claude Code, on a model you run yourself, with every scaffolding decision visible in the log, every session replayable, and no subscription.

---

## Why codii exists

The best open-weight coding models in 2025–2026 — Gemma 4, Qwen3-Coder, Devstral — sit within five to eight percentage points of Claude Sonnet on coding benchmarks. The hardware to run them is a one-time purchase or free (Colab). Yet every attempt to get autonomous agentic coding behavior from a local model hits the same wall: the model becomes a chatbot. It describes what it would do. It does not do it. Files are not created. Commands are not executed. The loop does not close.

The cause is not model quality. It is scaffolding mismatch. Agentic coding runtimes were designed around Claude and its specific tool-calling behavior. Pour a different model into that scaffold and the behavior degrades — not because the model is worse, but because the scaffold is wrong for it.

The research is consistent: varying scaffolding around a fixed model produces larger performance swings than varying the model inside a fixed scaffold. codii is the runtime that acts on that finding. **The harness adapts to the model**, not the other way around. Before any agentic action is taken, codii probes the connected model, builds a capability fingerprint, and selects a scaffolding configuration tuned to that specific model's measured behavior.

---

## Installation

**Recommended (pipx — isolates codii from your project environments):**

```bash
pipx install codii
```

**Alternative:**

```bash
pip install codii
```

Both produce a `codii` command available immediately in your terminal.

**Python 3.11 or later is required.**

---

## Quick start

```bash
# Start a session (first run walks you through backend setup)
codii

# Probe a specific model directly
codii probe --backend ollama --model gemma4:27b

# Connect to a Colab tunnel
codii connect https://your-tunnel.trycloudflare.com

# View the decision log for the last session
codii decisions

# Inspect or override the current model's fingerprint
codii fingerprint show
codii fingerprint edit
```

On first run, codii auto-detects any locally-running Ollama or LM Studio instance, lists available models, and asks you to pick one. After selecting, it probes the model's capabilities and drops into a session prompt.

---

## How the probe works

Before the first session, codii runs four capability tests against the connected model. The probe takes roughly ten seconds and is cached; it does not re-run unless the model or backend changes.

**The four tests:**

1. **Tool call format** — sends a request with a tool definition and inspects the raw response to determine which format the model emits (`gemma4_tokens`, `hermes_xml`, `qwen_json`, `mistral_json`, `openai_json`, or none)
2. **Effective context window** — places a needle at 25%, 50%, and 90% of the model's claimed context and measures actual retrieval depth
3. **Reasoning token support** — detects whether the model emits `<think>`, `<thinking>`, or `<|begin_of_thought|>` delimiters
4. **Structured output reliability** — runs five JSON-schema requests and scores the fraction that parse correctly

**Example output:**

```
Family: gemma4  Format: gemma4_tokens  Context: 32k tokens
Structured output: 0.98  Reasoning: supported (<think>)
Scaffolding tier: 1 — Native tool calling in gemma4_tokens format, effective context 32k, scored 0.98 — Tier 1
```

The fingerprint is saved to `~/.codii/fingerprints/<backend>_<model>_<hash>.json`. If the probe produced wrong results, override values manually:

```bash
codii fingerprint edit
```

---

## Scaffolding tiers

The tier is selected automatically from the fingerprint. Every scaffolding decision is logged.

| Tier  | Condition                                                                      | Behavior                                                                                       |
| ----- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| **1** | Native tool calling verified, structured output ≥ 0.9, effective context ≥ 16k | Full tool surface, native JSON definitions, parser matched to model format                     |
| **2** | Native tool calling unreliable or absent, structured output ≥ 0.5              | Prompt-engineered XML tool format with examples, max 7 tools exposed, repair enabled           |
| **3** | Structured output < 0.5                                                        | Heavily guided natural-language format, max 3 tools, step-by-step instructions, generic parser |

Tier 1 sends native tool schemas to the model and relies on its built-in tool-calling behavior. Tier 2 injects the tool schema into the system prompt as XML and teaches the model the format with few-shot examples. Tier 3 reduces the tool surface to the minimum required and instructs the model explicitly on each step.

---

## Supported models

| Family                    | Formats detected          | Notes                                             |
| ------------------------- | ------------------------- | ------------------------------------------------- |
| **Gemma 4**               | `gemma4_tokens`           | Six-token delimiter structure; Ollama and vLLM    |
| **Qwen / Qwen3-Coder**    | `hermes_xml`, `qwen_json` | Hermes XML or native JSON depending on deployment |
| **Mistral / Devstral**    | `mistral_json`            | `[TOOL_CALLS]` marker + JSON array                |
| **Llama derivatives**     | `openai_json`             | OpenAI-compatible with model-specific quirks      |
| **Deepseek**              | `openai_json`             | Standard OpenAI-compatible                        |
| **Phi**                   | `openai_json`             | Standard OpenAI-compatible                        |
| **Any OpenAI-compatible** | `openai_json`             | Generic fallback with repair                      |

If a model emits a format that is not recognized, codii falls back to the generic parser, which applies eight levels of repair heuristics before giving up.

---

## Decision log

Every scaffolding adaptation codii makes is recorded in a human-readable log. The log covers: tier selection rationale, which parser was dispatched, every repair attempt and which heuristic succeeded, failure archetype interventions, permission decisions, and circuit-breaker activations.

```bash
# Show all decisions from the last session
codii decisions

# Filter by type
codii decisions --type repair
codii decisions --type tier_select
```

The log is also written as JSONL to `~/.codii/sessions/<session-id>/decisions.jsonl` for programmatic use and future replay.

---

## No telemetry

codii does not phone home. Every HTTP request goes to your configured model endpoint and nowhere else. No usage data, no error reporting, no analytics. Verifiable by reading the source: the only outbound HTTP client is in `src/codii/connection/`, and it speaks only to the endpoint you configure.

---

## Project status

| Version  | Status      | Scope                                                                                               |
| -------- | ----------- | --------------------------------------------------------------------------------------------------- |
| **v0.1** | Complete    | Connection layer, capability probe, fingerprint store, scaffolding tier selection, decision log     |
| **v0.2** | In progress | Wire-level parser and repair for all major model families, basic agentic loop with core tools       |
| **v0.3** | Planned     | Full loop with failure archetype mitigations, context compaction, subagent support, plan/edit modes |
| **v0.4** | Planned     | Session replay, Anthropic Messages API shim, polished Colab notebook                                |

v0.1 is stable and installable. v0.2 is actively developed on `main`.

---

## Contributing

Issues and pull requests are welcome. Before opening a PR:

- Run `pytest` — all tests must pass
- Run `mypy --strict src/codii` — no new type errors
- Run `ruff check src/ tests/` — no lint errors

The `SYSTEM_DESIGN_DOCUMENT.md` in the repository root is the authoritative specification for intended behavior. If a PR changes behavior that the design document describes, update the document in the same commit.

---

_Local models, full agentic coding, no subscription._
