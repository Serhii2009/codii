"""Rich + prompt_toolkit integration. Called in alternation, never concurrently."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Generator

# Lazy imports keep startup fast — these are only imported when the function is called.


@contextmanager
def ProbeSpinner(model_name: str) -> Generator[None, None, None]:
    """
    Show 'Probing <model>... (this takes about 10 seconds)' as a stable single line.
    Uses Rich Live to keep the line in place.
    """
    from rich.console import Console
    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text

    console = Console()
    spinner = Spinner("dots", text=Text(f"Probing {model_name}... (this takes about 10 seconds)"))
    with Live(spinner, console=console, refresh_per_second=10):
        yield


async def ask_choice(prompt: str, options: list[str]) -> int:
    """
    Show a numbered menu via prompt_toolkit and return the 0-based index chosen.
    Returns 0 if options is empty.
    """
    from prompt_toolkit.shortcuts import PromptSession
    from prompt_toolkit.formatted_text import HTML

    if not options:
        return 0

    from rich.console import Console
    console = Console()
    console.print(f"\n[bold]{prompt}[/bold]")
    for i, opt in enumerate(options, 1):
        console.print(f"  [cyan]{i}[/cyan]  {opt}")
    console.print()

    _ps: PromptSession[str] = PromptSession()
    while True:
        try:
            raw = (await _ps.prompt_async(HTML("<ansicyan>Enter number: </ansicyan>"))).strip()
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
            console.print(f"[red]Please enter a number between 1 and {len(options)}.[/red]")
        except (ValueError, KeyboardInterrupt, EOFError):
            if len(options) == 1:
                return 0
            console.print("[red]Invalid selection.[/red]")


async def ask_text(prompt: str, *, default: str = "") -> str:
    """Single-line prompt_toolkit input."""
    from prompt_toolkit.shortcuts import PromptSession
    from prompt_toolkit.formatted_text import HTML

    placeholder = f" [{default}]" if default else ""
    _ps: PromptSession[str] = PromptSession()
    result = (await _ps.prompt_async(HTML(f"<ansicyan>{prompt}{placeholder}: </ansicyan>"))).strip()
    return result if result else default


async def confirm(prompt: str, *, default: bool = False) -> bool:
    """y/n confirmation prompt."""
    from prompt_toolkit.shortcuts import PromptSession
    from prompt_toolkit.formatted_text import HTML

    suffix = " [Y/n]" if default else " [y/N]"
    _ps: PromptSession[str] = PromptSession()
    while True:
        try:
            raw = (await _ps.prompt_async(HTML(f"<ansicyan>{prompt}{suffix}: </ansicyan>"))).strip().lower()
            if raw in ("y", "yes"):
                return True
            if raw in ("n", "no"):
                return False
            if raw == "":
                return default
        except (KeyboardInterrupt, EOFError):
            return False


def print_error(message: str, hint: str | None = None) -> None:
    """Print an error with optional hint using Rich."""
    from rich.console import Console
    console = Console(stderr=True)
    console.print(f"[red bold]Error:[/red bold] {message}")
    if hint:
        console.print(f"[yellow]Hint:[/yellow] {hint}")


def print_info(message: str) -> None:
    from rich.console import Console
    Console().print(f"[dim]{message}[/dim]")


def print_success(message: str) -> None:
    from rich.console import Console
    Console().print(f"[green]✓[/green] {message}")


def print_techne_mark(model: str | None = None, tier: int | None = None) -> None:
    """Print the Techne ASCII mark on startup."""
    from rich.console import Console
    from techne import __version__

    console = Console()
    # Three-line ASCII mark evoking a weaving hand tool (teks- root)
    mark = (
        "╔╦╦╗ ╔╦╦╗\n"
        "║  ║ ║  ║  techne\n"
        "╚╩╩╝ ╚╩╩╝"
    )
    console.print(f"[cyan]{mark}[/cyan]")
    status_parts = [f"v{__version__}"]
    if model:
        status_parts.append(model)
    if tier is not None:
        status_parts.append(f"tier {tier}")
    console.print(f"[dim]{' · '.join(status_parts)}[/dim]")
    console.print()
