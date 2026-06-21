"""Command-line interface for the Support Copilot (Phase 1).

copilot ingest            # build the Qdrant + BM25 indexes from data/docs
copilot ask "question"    # retrieve → generate a cited answer
copilot retrieve "query"  # debug: show retrieved chunks (no LLM call)
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from backend.config import get_settings

app = typer.Typer(
    add_completion=False,
    help="Vendora Support Copilot — agentic RAG CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest() -> None:
    """Load docs, chunk, embed, and build the Qdrant + BM25 indexes."""
    from backend.ingestion.ingest import run_ingestion

    settings = get_settings()
    console.print(f"[bold]Ingesting[/] from [cyan]{settings.docs_dir}[/] …")
    with console.status("Embedding & indexing (first run downloads the model)…"):
        report = run_ingestion(settings)

    table = Table(show_header=False, box=None)
    table.add_row("Documents", str(report.documents))
    table.add_row("Chunks", str(report.chunks))
    table.add_row("Embedding dim", str(report.embedding_dim))
    table.add_row("Collection", report.collection)
    table.add_row("Backend", report.backend)
    console.print(Panel(table, title="[green]Ingestion complete[/]", expand=False))


@app.command()
def retrieve(
    query: str = typer.Argument(..., help="Query to retrieve context for."),
    top_k: int = typer.Option(None, "--top-k", "-k", help="Override final_top_k."),
) -> None:
    """Show the chunks the hybrid retriever returns for a query (no LLM)."""
    from backend.retrieval.hybrid import build_retriever

    settings = get_settings()
    retriever = build_retriever(settings)
    if top_k:
        retriever.final_top_k = top_k

    results = retriever.retrieve(query)
    console.print(f"\n[bold]Top {len(results)} chunks for:[/] [italic]{query}[/]\n")
    for i, scored in enumerate(results, start=1):
        c = scored.chunk
        preview = c.text[:300] + ("…" if len(c.text) > 300 else "")
        console.print(
            Panel(
                preview,
                title=f"[cyan][{i}] {c.title}[/] — {c.category}  (score {scored.score:.4f})",
                expand=False,
            )
        )


@app.command()
def ask(
    question: str = typer.Argument(..., help="The customer question to answer."),
    show_contexts: bool = typer.Option(
        False, "--show-contexts", help="Also print the retrieved context chunks."
    ),
) -> None:
    """Retrieve context and generate a grounded, cited answer."""
    from backend.chain.baseline import build_chain

    chain = build_chain()
    with console.status("Retrieving and generating…"):
        result = chain.answer(question)

    console.print(Panel(result.answer, title="[green]Answer[/]", expand=False))

    if result.citations:
        table = Table(title="Sources", show_lines=False)
        table.add_column("Marker", style="cyan", no_wrap=True)
        table.add_column("Document")
        table.add_column("Category", style="dim")
        for cit in result.citations:
            table.add_row(cit.marker, cit.title, cit.category)
        console.print(table)
    else:
        console.print("[yellow]No citations were produced.[/]")

    console.print(f"[dim]Model: {result.model}[/]")

    if show_contexts:
        for i, scored in enumerate(result.contexts, start=1):
            console.print(
                Panel(
                    scored.chunk.text[:400],
                    title=f"[{i}] {scored.chunk.title} (score {scored.score:.4f})",
                    expand=False,
                )
            )


if __name__ == "__main__":
    app()
