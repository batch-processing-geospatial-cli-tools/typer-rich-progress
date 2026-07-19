"""Optional Typer integration.

Typer is an extra, not a dependency: the progress machinery is useful from a plain
``argparse`` script or a library, and forcing Click and Typer into that dependency tree
would be rude. Importing this module without Typer installed raises a clear, actionable
error rather than an ``ImportError`` from three frames down — the pattern described in
"Handling Missing Dependencies Gracefully in Click Apps" on batch-processing.com.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.console import Console

from .progress import BatchProgress

__all__ = ["ProgressOptions", "typer_progress_options"]


def _require_typer() -> Any:
    try:
        import typer
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise ImportError(
            "Typer integration requires the 'typer' extra. Install it with: uv sync --extra typer"
        ) from exc
    return typer


@dataclass(frozen=True)
class ProgressOptions:
    """The two reusable Typer option declarations, plus a factory to apply them.

    Attributes:
        progress: Option object for ``--progress/--no-progress``.
        workers: Option object for ``--workers``.
    """

    progress: Any
    workers: Any

    @staticmethod
    def build(
        total: int | None,
        description: str = "Processing",
        *,
        progress: bool = True,
        workers: int = 4,
        console: Console | None = None,
    ) -> BatchProgress:
        """Turn parsed option values into a configured :class:`BatchProgress`.

        ``progress=False`` maps to ``enabled=False`` rather than to a null object, so the
        counters and the final summary line still work — a ``--no-progress`` run should
        still tell you what happened, just without the animation.
        """
        return BatchProgress(
            total=total,
            description=description,
            workers=workers,
            console=console,
            enabled=False if not progress else None,
        )


def typer_progress_options(
    *,
    default_workers: int = 4,
    workers_help: str = "Number of parallel workers.",
    progress_help: str = "Show a live progress display.",
) -> ProgressOptions:
    """Return reusable ``--progress/--no-progress`` and ``--workers`` declarations.

    Example:
        >>> import typer                                    # doctest: +SKIP
        >>> from typing import Annotated                    # doctest: +SKIP
        >>> OPTS = typer_progress_options()                 # doctest: +SKIP
        >>> @app.command()                                  # doctest: +SKIP
        ... def run(
        ...     progress: Annotated[bool, OPTS.progress] = True,
        ...     workers: Annotated[int, OPTS.workers] = 4,
        ... ) -> None:
        ...     with OPTS.build(len(items), "Warping", progress=progress, workers=workers) as p:
        ...         map_parallel(warp, items, workers=workers, progress=p)

    Raises:
        ImportError: If the ``typer`` extra is not installed.
    """
    typer = _require_typer()
    return ProgressOptions(
        progress=typer.Option("--progress/--no-progress", help=progress_help),
        workers=typer.Option(
            "--workers",
            "-j",
            min=1,
            help=f"{workers_help} (default: {default_workers})",
        ),
    )
