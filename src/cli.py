import sys
import typer
from pathlib import Path
from rich.console import Console
from rich.table import Table
from dotenv import load_dotenv

from src.agent import VideoClipperAgent
from src.video_cutter import cut_clip, VideoCutError

load_dotenv()

app = typer.Typer()
console = Console()


@app.command()
def clip(
    video: str = typer.Argument(..., help="Path to input video file"),
    transcript: str = typer.Argument(..., help="Target transcript phrase to cut at"),
    output: str = typer.Option("output_clip.mp4", help="Path for the output clip"),
    duration: float = typer.Option(15.0, help="Length of the output clip in seconds"),
    log_path: str = typer.Option("decision_log.json", help="Path to write the decision log JSON"),
    disable: list[str] = typer.Option(
        [], help="Source(s) to force-disable for testing, e.g. --disable external_stt --disable local_whisper"
    ),
):
    """Find a cut point for TARGET_TRANSCRIPT in VIDEO and produce a clip."""

    if not Path(video).exists():
        console.print(f"[bold red]Error:[/bold red] video file not found: {video}")
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]Starting agent[/bold cyan] on '{video}' for phrase: \"{transcript}\"\n")

    agent = VideoClipperAgent()

    if disable:
        agent.providers = [p for p in agent.providers if p.name not in disable]
        console.print(f"[yellow]Disabled sources for this run: {', '.join(disable)}[/yellow]\n")
    decision_log = agent.find_cut_point(video, transcript)

    _print_decision_table(decision_log)

    decision_log.to_json_file(log_path)
    console.print(f"\n[dim]Full decision log written to {log_path}[/dim]")

    if decision_log.final_decision is None:
        console.print("\n[bold red]All sources failed.[/bold red] No cut point could be determined.")
        raise typer.Exit(code=1)

    final = decision_log.final_decision
    console.print(
        f"\n[bold green]Final decision:[/bold green] method={final.method.value}, "
        f"timestamp={final.timestamp:.2f}s, confidence={final.confidence:.0%}"
    )

    try:
        cut_clip(video, final.timestamp, output, clip_duration_s=duration)
    except VideoCutError as e:
        console.print(f"\n[bold red]Video cutting failed:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]✓ Clip written to {output}[/bold green]")


def _print_decision_table(decision_log):
    table = Table(title="Agent Decision Trail")
    table.add_column("Method", style="cyan")
    table.add_column("Success", style="bold")
    table.add_column("Confidence")
    table.add_column("Reason")

    for attempt in decision_log.attempts:
        status = "[green]✓[/green]" if attempt.success else "[red]✗[/red]"
        confidence_str = f"{attempt.confidence:.0%}" if attempt.success else "-"
        table.add_row(attempt.method.value, status, confidence_str, attempt.reason)

    console.print(table)


if __name__ == "__main__":
    app()