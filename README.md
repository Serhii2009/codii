# Techne

> Techne is a terminal-native agentic coding runtime for local open-weight models. Point it at any model exposed through Ollama, vLLM, LM Studio, or a Colab tunnel, and Techne probes what that model can actually do, selects scaffolding tuned to its real capabilities, parses and repairs its tool calls at the wire level, and runs a full agentic loop that writes files, runs commands, and completes tasks — not describes them. The same autonomous behavior you get from Claude Code, on a model you run yourself, with every scaffolding decision visible in the log, every session replayable, and no subscription.

## Getting Started

### Installation

**Recommended (pipx — isolates the tool from your Python environment):**

```bash
pip install pipx
pipx install techne
```

**Alternative (pip install directly):**

```bash
pip install techne
```

Both produce a `techne` command available globally in your terminal immediately after installation.

### First Run

```bash
techne
```

Techne detects any locally-running models (Ollama, LM Studio) automatically. If found, it lists available models and asks you to pick one. If not found, it walks you through selecting a backend. After connecting, it probes the model's capabilities and drops into a session prompt.

### Probe a Model

```bash
# Probe the currently configured model
techne probe

# Probe with full trace output
techne probe --verbose

# Probe a specific model directly
techne probe --backend ollama --model gemma4:27b
```

The probe runs four tests in about 10 seconds and produces a capability fingerprint:

```
Family: gemma4  Format: gemma4_tokens  Context: 32k tokens
Structured output: 0.98  Reasoning: supported (<think>)
Scaffolding tier: 1 — Native tool calling in gemma4_tokens format, effective context 32k, scored 0.98 — Tier 1
```

The fingerprint is saved to `~/.techne/fingerprints/` as JSON.

### Connect to a Colab Tunnel

```bash
techne connect https://your-colab-tunnel.trycloudflare.com
```

### View Decision Log

```bash
techne decisions
techne decisions --type repair
techne decisions --since 10
```

### Edit a Fingerprint

If the probe produced wrong results, override values manually:

```bash
techne fingerprint edit
```

## What Version 0.1 Does

- Connects to Ollama, vLLM, LM Studio, or any OpenAI-compatible endpoint
- Probes model capabilities: tool-call format, effective context window, reasoning support, structured output reliability
- Selects the appropriate scaffolding tier (1, 2, or 3) based on measured capabilities
- Saves a structured fingerprint to disk
- Runs a full agentic session: reads files, writes files, executes commands, completes tasks

## Supported Models

Primary targets (specifically tuned):
- **Gemma 4** (Ollama, vLLM) — native tool calling via `<|tool_call|>` tokens
- **Gemma 3** (Ollama) — prompt-engineered tool calling

Also supported:
- Qwen (Hermes XML and native JSON formats)
- Mistral / Devstral
- Llama derivatives
- Any OpenAI-compatible model

## The Fingerprint

After probing, inspect the fingerprint:

```bash
techne fingerprint show
```

The fingerprint lives at `~/.techne/fingerprints/<backend>_<model>_<hash>.json`.

## No Telemetry

Techne does not phone home. Every HTTP request goes to your configured local model endpoint and nowhere else. Verifiable by reading the source.

---

*Local models, full agentic coding, no subscription.*
