from __future__ import annotations

import io
from typing import Annotated

import typer
from rich.console import Console
from typer.testing import CliRunner

import typer_rich_progress
from typer_rich_progress import BatchProgress, map_parallel
from typer_rich_progress.typer_support import ProgressOptions, typer_progress_options

runner = CliRunner()

# Module level on purpose: Typer resolves the annotations by name against the defining
# module's globals, so the options object has to be reachable from there.
opts = typer_progress_options()


def triple(n: int) -> int:
    return n * 3


def build_app() -> typer.Typer:
    app = typer.Typer()

    @app.command()
    def run(
        count: int = 5,
        progress: Annotated[bool, opts.progress] = True,
        workers: Annotated[int, opts.workers] = 2,
    ) -> None:
        console = Console(file=io.StringIO(), width=100)
        with opts.build(
            count, "Tripling", progress=progress, workers=workers, console=console
        ) as p:
            results = map_parallel(triple, range(count), workers=workers, progress=p)
        typer.echo(p.summary())
        typer.echo(f"sum={sum(results)}")

    return app


def test_options_are_exported_lazily_from_the_package():
    assert typer_rich_progress.typer_progress_options is typer_progress_options
    assert typer_rich_progress.ProgressOptions is ProgressOptions


def test_unknown_attribute_still_raises():
    import pytest

    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        typer_rich_progress.nope  # noqa: B018


def test_cli_runs_with_progress_enabled():
    result = runner.invoke(build_app(), ["--count", "4"])
    assert result.exit_code == 0, result.output
    assert "Tripling: 4/4 (100.0%)" in result.output
    assert "sum=18" in result.output


def test_cli_honours_no_progress():
    result = runner.invoke(build_app(), ["--count", "3", "--no-progress"])
    assert result.exit_code == 0, result.output
    assert "sum=9" in result.output


def test_workers_option_is_validated_by_typer():
    result = runner.invoke(build_app(), ["--workers", "0"])
    assert result.exit_code != 0
    assert "workers" in result.output.lower()


def test_workers_short_flag_is_accepted():
    result = runner.invoke(build_app(), ["--count", "2", "-j", "1"])
    assert result.exit_code == 0, result.output
    assert "sum=3" in result.output


def test_build_returns_a_disabled_display_when_progress_is_false():
    console = Console(file=io.StringIO(), force_terminal=True, width=100)
    p = ProgressOptions.build(10, "Warping", progress=False, console=console)
    assert isinstance(p, BatchProgress)
    assert p.animate is False
    assert p.fallback_reason == "explicitly disabled"
