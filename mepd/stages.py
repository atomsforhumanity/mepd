"""Which stage a long run is in, for a terminal view to show (`mepd channels`
uses it: mepd.cli_channels_view).

A run calls `enter("conformers")` and so on at its stage boundaries. The call
does nothing unless a view listens, and only the process that started
listening is heard: forked workers inherit the listener but not the terminal.
What each stage found is read from the run's own files (stats.json, pairs/,
ts/), never from here.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

_listener: Optional[Callable[[str], None]] = None
_pid: Optional[int] = None


def listen(fn: Optional[Callable[[str], None]]) -> None:
    """Send this process's stage names to `fn` (None stops)."""
    global _listener, _pid
    _listener, _pid = fn, (os.getpid() if fn is not None else None)


def enter(name: str) -> None:
    """The run has reached stage `name`."""
    if _listener is None or os.getpid() != _pid:
        return
    try:
        _listener(name)
    except Exception:
        pass
