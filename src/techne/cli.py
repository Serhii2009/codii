"""
Entry point for the `techne` command.
All heavy imports are inside command handlers to keep startup under 1 second.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any


# ── Adapter factory ────────────────────────────────────────────────────────────

def _build_adapter(backend_cfg: dict[str, Any]) -> Any:
    """Construct the right BackendAdapter from a backend config dict."""
    from techne.connection.ollama import OllamaAdapter
    from techne.connection.vllm import VllmAdapter
    from techne.connection.lmstudio import LMStudioAdapter
    from techne.connection.openai_compat import GenericOpenAIAdapter

    btype = backend_cfg.get("type", "openai_compat")
    endpoint = backend_cfg.get("endpoint", "")
    model = backend_cfg.get("model", "")
    api_key = backend_cfg.get("api_key", "")

    match btype:
        case "ollama":
            return OllamaAdapter(endpoint=endpoint, model=model, api_key=api_key)
        case "vllm":
            return VllmAdapter(endpoint=endpoint, model=model, api_key=api_key)
        case "lmstudio":
            return LMStudioAdapter(endpoint=endpoint, model=model, api_key=api_key)
        case _:
            return GenericOpenAIAdapter(endpoint=endpoint, model=model, api_key=api_key)


# ── Commands ───────────────────────────────────────────────────────────────────

async def _run_probe_async(
    adapter: Any,
    *,
    verbose: bool = False,
    max_context_tokens: int = 32000,
) -> Any:
    """Run probe, save fingerprint, print report. Returns the fingerprint."""
    from techne.probe.runner import run_probe
    from techne.fingerprint.store import save_fingerprint
    from techne.fingerprint.report import print_probe_report
    from techne.display.terminal import ProbeSpinner
    from rich.console import Console

    console = Console()

    with ProbeSpinner(adapter.model):
        fp = await run_probe(
            adapter,
            max_context_tokens=max_context_tokens,
        )

    path = save_fingerprint(fp)
    console.print()
    print_probe_report(fp, verbose=verbose)
    console.print(f"\n[dim]Fingerprint saved to: {path}[/dim]")
    return fp


def _cmd_probe(args: argparse.Namespace) -> None:
    from techne.config import load_config, get_active_backend
    from techne.display.terminal import print_error
    from techne.errors import TechneError, no_backend_configured

    config = load_config()
    backend_cfg = get_active_backend(config)

    # Allow CLI overrides
    if args.backend or args.endpoint or args.model:
        btype = args.backend or (backend_cfg or {}).get("type", "openai_compat")
        # Build default endpoint per backend type if not provided
        default_endpoints = {
            "ollama": "http://localhost:11434",
            "lmstudio": "http://localhost:1234",
        }
        endpoint = args.endpoint or (backend_cfg or {}).get("endpoint") or default_endpoints.get(btype, "")
        model = args.model or (backend_cfg or {}).get("model", "")
        backend_cfg = {"type": btype, "endpoint": endpoint, "model": model}

    if not backend_cfg:
        print_error(no_backend_configured().message, no_backend_configured().hint)
        sys.exit(1)

    if not backend_cfg.get("model"):
        print_error("No model specified.", hint="Add --model <name> or configure one with 'techne'.")
        sys.exit(1)

    adapter = _build_adapter(backend_cfg)

    try:
        asyncio.run(_run_probe_async(adapter, verbose=args.verbose))
    except TechneError as e:
        print_error(e.message, e.hint)
        sys.exit(1)


def _cmd_fingerprint_edit(args: argparse.Namespace) -> None:
    import os
    from techne.config import load_config, get_active_backend
    from techne.fingerprint.store import find_fingerprint_for_backend, fingerprint_path
    from techne.display.terminal import print_error, print_info
    from rich.console import Console

    console = Console()
    config = load_config()
    backend_cfg = get_active_backend(config)

    if not backend_cfg:
        print_error("No backend configured.", hint="Run 'techne' to set one up.")
        sys.exit(1)

    fp = find_fingerprint_for_backend(backend_cfg)
    if not fp:
        print_error(
            "No fingerprint found for the current model.",
            hint="Run 'techne probe' first.",
        )
        sys.exit(1)

    path = fingerprint_path(fp.backend, fp.model, fp.quant_hash)
    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL")

    if editor:
        import subprocess
        subprocess.run([editor, str(path)])
    else:
        console.print(f"[yellow]$EDITOR is not set.[/yellow]")
        console.print(f"Edit the fingerprint manually at:")
        console.print(f"  [cyan]{path}[/cyan]")
        console.print(
            "\nSet overrides in the [bold]user_overrides[/bold] key, e.g.:\n"
            '  "user_overrides": {"tier": 1, "tool_call_format": "gemma4_tokens"}'
        )


async def _cmd_connect_async(url: str) -> None:
    from techne.connection.openai_compat import GenericOpenAIAdapter
    from techne.config import save_config, load_config
    from techne.display.terminal import print_error, print_success
    from techne.errors import TechneError, endpoint_unreachable
    from rich.console import Console

    console = Console()

    if not url.startswith(("http://", "https://")):
        print_error(f"Invalid URL: {url}", hint="URL must start with http:// or https://")
        sys.exit(1)

    console.print(f"[dim]Checking endpoint {url}...[/dim]")

    adapter = GenericOpenAIAdapter(endpoint=url, model="")
    if not await adapter.health_check():
        print_error(
            f"Cannot reach endpoint at {url}",
            hint="Check that the server is running and accessible.",
        )
        sys.exit(1)

    models = await adapter.list_models()
    if not models:
        print_error(
            f"Endpoint {url} is reachable but returned no models.",
            hint="Check that a model is loaded on the server.",
        )
        sys.exit(1)

    from techne.display.terminal import ask_choice
    if len(models) == 1:
        chosen_model = models[0]
        print_success(f"Using model: {chosen_model}")
    else:
        idx = await ask_choice("Choose a model:", models)
        chosen_model = models[idx]

    config = load_config()
    config["backend"] = {
        "type": "openai_compat",
        "endpoint": url,
        "model": chosen_model,
    }
    save_config(config)
    print_success(f"Connected to {url} with model {chosen_model}")

    adapter.model = chosen_model
    try:
        await _run_probe_async(adapter)
    except TechneError as e:
        print_error(e.message, e.hint)
        sys.exit(1)


def _cmd_connect(args: argparse.Namespace) -> None:
    asyncio.run(_cmd_connect_async(args.url))


async def _first_run_setup_async() -> dict[str, Any] | None:
    """Detect local backends, ask user to configure one. Returns backend_cfg or None."""
    from techne.connection.ollama import OllamaAdapter, DEFAULT_ENDPOINT as OLLAMA_DEFAULT
    from techne.connection.lmstudio import LMStudioAdapter, DEFAULT_ENDPOINT as LMS_DEFAULT
    from techne.config import save_config, load_config
    from techne.display.terminal import ask_choice, ask_text, print_info, print_success
    from rich.console import Console

    console = Console()
    console.print("[bold]No model configured. Let's set one up.[/bold]\n")

    # Auto-detect local backends
    detected: list[tuple[str, str, str]] = []  # (label, type, endpoint)

    ollama_ok = await OllamaAdapter(endpoint=OLLAMA_DEFAULT).health_check()
    if ollama_ok:
        detected.append(("Ollama (detected at localhost:11434)", "ollama", OLLAMA_DEFAULT))

    lms_ok = await LMStudioAdapter(endpoint=LMS_DEFAULT).health_check()
    if lms_ok:
        detected.append(("LM Studio (detected at localhost:1234)", "lmstudio", LMS_DEFAULT))

    options = [label for label, _, _ in detected] + [
        "vLLM (enter endpoint URL)",
        "Custom OpenAI-compatible endpoint",
        "Colab tunnel URL (use 'techne connect <url>')",
    ]

    idx = await ask_choice("Choose a backend:", options)

    if idx < len(detected):
        _, btype, endpoint = detected[idx]
    elif options[idx].startswith("vLLM"):
        btype = "vllm"
        endpoint = await ask_text("vLLM endpoint URL", default="http://localhost:8000")
    elif options[idx].startswith("Colab"):
        console.print(
            "\n[dim]For Colab tunnels, use:[/dim] [cyan]techne connect <url>[/cyan]\n"
        )
        return None
    else:
        btype = "openai_compat"
        endpoint = await ask_text("Endpoint URL", default="http://localhost:8080")

    # List models
    adapter = _build_adapter({"type": btype, "endpoint": endpoint, "model": ""})
    console.print(f"[dim]Fetching models from {endpoint}...[/dim]")

    try:
        models = await adapter.list_models()
    except Exception as e:
        from techne.display.terminal import print_error
        print_error(f"Could not list models: {e}")
        models = []

    if not models:
        model_name = await ask_text("Enter model name manually")
    elif len(models) == 1:
        model_name = models[0]
        print_success(f"Using model: {model_name}")
    else:
        midx = await ask_choice("Choose a model:", models)
        model_name = models[midx]

    backend_cfg = {"type": btype, "endpoint": endpoint, "model": model_name}
    config = load_config()
    config["backend"] = backend_cfg
    save_config(config)

    return backend_cfg


def _cmd_default(args: argparse.Namespace) -> None:
    """
    techne with no subcommand:
      - First run → setup → probe
      - Configured → start agentic session (Phase 2) or show probe result
    """
    from techne.config import load_config, get_active_backend
    from techne.fingerprint.store import find_fingerprint_for_backend
    from techne.display.terminal import print_techne_mark, print_error
    from techne.errors import TechneError
    from rich.console import Console

    console = Console()
    config = load_config()
    backend_cfg = get_active_backend(config)

    # First-run setup
    if not backend_cfg:
        backend_cfg = asyncio.run(_first_run_setup_async())
        if not backend_cfg:
            return

    adapter = _build_adapter(backend_cfg)
    fp = find_fingerprint_for_backend(backend_cfg)

    # Run probe if no fingerprint exists
    if fp is None:
        try:
            fp = asyncio.run(_run_probe_async(adapter))
        except TechneError as e:
            print_error(e.message, e.hint)
            sys.exit(1)

    caps = fp.effective_capabilities()
    print_techne_mark(model=fp.model, tier=caps.tier)

    # Determine workspace (CWD by default)
    from pathlib import Path
    workspace = Path.cwd()

    # Build scaffolding config
    from techne.scaffolding.selector import select_scaffolding
    scaffolding = select_scaffolding(fp, backend=backend_cfg.get("type", "openai_compat"))

    # Start agentic loop
    from techne.loop.runner import run_session
    asyncio.run(run_session(adapter, fp, scaffolding, workspace))


def _cmd_decisions(args: argparse.Namespace) -> None:
    """Show the decision log for the most recent session."""
    from techne.config import config_dir
    from techne.decisions.logger import show_decisions
    from techne.display.terminal import print_error
    from rich.console import Console

    sessions_dir = config_dir() / "sessions"
    if not sessions_dir.exists() or not any(sessions_dir.iterdir()):
        Console().print("[dim]No sessions found yet.[/dim]")
        return

    # Find the most recent session
    session_dirs = sorted(sessions_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not session_dirs:
        Console().print("[dim]No sessions found.[/dim]")
        return

    session_dir = session_dirs[0]
    if not (session_dir / "decisions.jsonl").exists():
        Console().print(f"[dim]No decision log found in {session_dir.name}[/dim]")
        return

    output = show_decisions(
        session_dir,
        type_filter=getattr(args, "type", None),
    )
    Console().print(output)


# ── Main entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="techne",
        description="Terminal-native agentic coding runtime for local open-weight models",
    )
    sub = parser.add_subparsers(dest="command")

    # techne probe
    probe_p = sub.add_parser("probe", help="Run capability probe against a model")
    probe_p.add_argument("--verbose", "-v", action="store_true", help="Show full probe trace")
    probe_p.add_argument("--backend", help="Backend type: ollama, vllm, lmstudio, openai_compat")
    probe_p.add_argument("--endpoint", help="Endpoint URL")
    probe_p.add_argument("--model", help="Model name")

    # techne fingerprint
    fp_p = sub.add_parser("fingerprint", help="Manage capability fingerprints")
    fp_sub = fp_p.add_subparsers(dest="fp_command")
    fp_sub.add_parser("edit", help="Edit the current model's fingerprint")
    fp_sub.add_parser("show", help="Show the current model's fingerprint")
    fp_sub.add_parser("list", help="List all stored fingerprints")

    # techne connect
    connect_p = sub.add_parser("connect", help="Connect to a remote endpoint (e.g. Colab tunnel)")
    connect_p.add_argument("url", help="Endpoint URL")

    # techne decisions
    dec_p = sub.add_parser("decisions", help="Show decision log for the most recent session")
    dec_p.add_argument("--type", help="Filter by decision type (e.g. repair, tier_select)")
    dec_p.add_argument("--since", type=int, metavar="MINUTES", help="Show decisions from last N minutes")

    args = parser.parse_args()

    match args.command:
        case None:
            _cmd_default(args)
        case "probe":
            _cmd_probe(args)
        case "fingerprint":
            match getattr(args, "fp_command", None):
                case "edit":
                    _cmd_fingerprint_edit(args)
                case "show":
                    _cmd_fingerprint_show(args)
                case "list":
                    _cmd_fingerprint_list(args)
                case _:
                    _cmd_fingerprint_edit(args)
        case "connect":
            _cmd_connect(args)
        case "decisions":
            _cmd_decisions(args)
        case _:
            parser.print_help()


def _cmd_fingerprint_show(args: argparse.Namespace) -> None:
    from techne.config import load_config, get_active_backend
    from techne.fingerprint.store import find_fingerprint_for_backend
    from techne.fingerprint.report import print_probe_report
    from techne.display.terminal import print_error

    config = load_config()
    backend_cfg = get_active_backend(config)
    if not backend_cfg:
        print_error("No backend configured.")
        sys.exit(1)

    fp = find_fingerprint_for_backend(backend_cfg)
    if not fp:
        print_error("No fingerprint found.", hint="Run 'techne probe' first.")
        sys.exit(1)

    print_probe_report(fp, verbose=True)


def _cmd_fingerprint_list(args: argparse.Namespace) -> None:
    from techne.fingerprint.store import list_fingerprints
    from rich.console import Console
    from rich.table import Table

    fps = list_fingerprints()
    console = Console()

    if not fps:
        console.print("[dim]No fingerprints stored yet.[/dim]")
        return

    table = Table(title="Stored Fingerprints")
    table.add_column("Backend", style="cyan")
    table.add_column("Model", style="white")
    table.add_column("Family", style="dim")
    table.add_column("Format", style="dim")
    table.add_column("Tier", style="bold")
    table.add_column("Created", style="dim")

    for fp in fps:
        caps = fp.effective_capabilities()
        table.add_row(
            fp.backend,
            fp.model,
            caps.family,
            caps.tool_call_format,
            str(caps.tier),
            fp.created_at.strftime("%Y-%m-%d %H:%M"),
        )

    console.print(table)
