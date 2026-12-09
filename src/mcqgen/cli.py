"""Command-line interface: `mcqgen run | eval | score`."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Annotated

import typer

from .config import PipelineConfig

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="PipelineConfig JSON")]
NOpt = Annotated[int | None, typer.Option("--n", "-n", help="Max MCQs per document")]
SeedOpt = Annotated[int | None, typer.Option(help="Random seed for option shuffling")]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v")]
LogJsonOpt = Annotated[bool, typer.Option("--log-json", help="Log one JSON object per line")]


class JsonFormatter(logging.Formatter):
    """One JSON object per record; `extra={...}` fields (doc, stage, reason...) become keys."""

    _STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        out.update({k: v for k, v in vars(record).items() if k not in self._STANDARD})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


def _setup(verbose: bool, log_json: bool = False) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if log_json
                         else logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, handlers=[handler])
    if not verbose:
        # An env var instead of importing transformers here: with generator="llm" the main
        # process must not load PyTorch (see pipeline.prepare_isolated).
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


@app.command()
def run(
    document: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out: Annotated[Path | None, typer.Option(help="Output folder [outputs/<stem>]")] = None,
    config: ConfigOpt = None,
    n: NOpt = None,
    seed: SeedOpt = None,
    verbose: VerboseOpt = False,
    log_json: LogJsonOpt = False,
) -> None:
    """Generate MCQs for one document and write the stage artifacts."""
    _setup(verbose, log_json)
    from .pipeline import run as run_pipeline
    from .pipeline import write_artifacts

    cfg = PipelineConfig.load(config).overrides(mcq_target=n, seed=seed)
    from .ingest import IngestError

    try:
        result = run_pipeline(document, cfg)
    except IngestError as e:
        typer.echo(f"error ({e.code}): {e}", err=True)
        raise typer.Exit(2) from None
    for warning in result.ingest_info.get("warnings", []):
        typer.echo(f"warning: {warning}", err=True)
    out_dir = write_artifacts(result, out or Path("outputs") / document.stem)
    for i, q in enumerate(result.generation.mcqs, 1):
        typer.echo(f"\nQ{i} [{q.header}] {q.question}")
        for letter, opt in zip("ABCD", q.options):
            typer.echo(f"   {'*' if opt == q.answer else ' '}{letter}. {opt}")
    typer.echo(f"\n{len(result.generation.mcqs)} MCQs, {len(result.generation.rejections)} rejected -> {out_dir}")


@app.command("eval")
def eval_(
    documents: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    label: Annotated[str, typer.Option(help="Run name suffix")] = "run",
    config: ConfigOpt = None,
    n: NOpt = None,
    seed: SeedOpt = None,
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    verbose: VerboseOpt = False,
    log_json: LogJsonOpt = False,
) -> None:
    """Run the pipeline on documents and record metrics in a tracked run folder."""
    _setup(verbose, log_json)
    from .evaluate import evaluate

    cfg = PipelineConfig.load(config).overrides(mcq_target=n, seed=seed)
    run_dir = evaluate(list(documents), cfg, label, runs_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    typer.echo(json.dumps(metrics["aggregate"], indent=2))
    typer.echo(f"\nrun saved to {run_dir}")


@app.command()
def score(directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)]) -> None:
    """Compute metrics for an existing artifact folder (e.g. legacy/)."""
    from .evaluate import score_artifacts

    typer.echo(json.dumps(score_artifacts(directory), indent=2))


@app.command()
def compare(
    runs: Annotated[list[Path], typer.Argument(exists=True, file_okay=False)],
    per_doc: Annotated[bool, typer.Option("--per-doc", help="Add one row per document")] = False,
) -> None:
    """Compare the aggregate metrics of `mcqgen eval` run folders (Markdown table)."""
    from .compare import compare_table

    typer.echo(compare_table(list(runs), per_doc))


if __name__ == "__main__":
    app()
