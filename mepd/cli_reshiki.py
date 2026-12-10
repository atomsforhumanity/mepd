"""`mepd reshiki`: the ReShiki drawing editor the web app embeds (mepd/reshiki.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

reshiki_app = typer.Typer(help="ReShiki (reshiki.com, by Ameyanagi and contributors, MIT OR Apache-2.0): the "
                               "drawing editor mepd web embeds to draw reactions.", no_args_is_help=True)


@reshiki_app.command("setup")
def setup(
    from_file: Optional[Path] = typer.Option(None, "--from", exists=True, dir_okay=False,
                                             help="Use this copy of the package's tarball instead of downloading "
                                                  "it (checked against the same sha512)."),
):
    """Get ReShiki's editor now (done on first use otherwise): the pinned npm package, checked, kept under
    mepd's data folder."""
    from mepd import reshiki

    try:
        root = reshiki.install(from_file, say=typer.echo)
    except reshiki.AssetError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(f"ReShiki {reshiki.VERSION} ({reshiki.LICENSE}, {reshiki.AUTHORS}): {root}")


@reshiki_app.command("status")
def status():
    """Where ReShiki's editor is, or that it is not here yet."""
    from mepd import reshiki

    root = reshiki.find()
    typer.echo(f"ReShiki {reshiki.VERSION}: {root}" if root else
               f"ReShiki {reshiki.VERSION}: not here yet ({'fetched on first use' if reshiki.download_allowed() else 'MEPD_NO_DOWNLOAD is set'})")
