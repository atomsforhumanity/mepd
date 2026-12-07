"""/llms.txt: how an AI agent uses mepd (https://llmstxt.org), public in every mode.

One source, llms.txt next to this module. Its MCP section, between the
`<!-- mcp:start -->` and `<!-- mcp:end -->` lines, is served only when the app
offers MCP; `{base_url}` in it becomes this server's address.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

SOURCE = Path(__file__).with_name("llms.txt")
PATH = "/llms.txt"
_MCP = re.compile(r"^<!-- mcp:start -->\n(.*?)^<!-- mcp:end -->\n", re.S | re.M)


def render(*, mcp: bool = False, base_url: str = "/") -> str:
    """The file's text, with its MCP section only when `mcp`."""
    text = SOURCE.read_text(encoding="utf-8")
    return _MCP.sub(lambda m: m.group(1).replace("{base_url}", base_url) if mcp else "", text)


def install(app: FastAPI, *, mcp: bool = False) -> None:
    """Answer GET /llms.txt before any login. Call after the auth middleware
    is added: middleware added later runs first."""

    @app.middleware("http")
    async def _llms_txt(request: Request, call_next):
        if request.url.path == PATH and request.method in ("GET", "HEAD"):
            return PlainTextResponse(render(mcp=mcp, base_url=str(request.base_url)),
                                     headers={"Cache-Control": "no-cache"})
        return await call_next(request)
