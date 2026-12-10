"""/llms.txt (mepd.web.llms): public in every mode, plain text, and its MCP
section only where the app offers MCP."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mepd.web import llms
from mepd.web.app import create_app
from mepd.web.demo import DemoPolicy

MCP_HEADING = "## Connect an AI agent (MCP)"


@pytest.mark.parametrize("mode", ["open", "auth", "demo"])
def test_public_plain_text_without_login(tmp_path, mode):
    kw = {"open": {}, "auth": {"auth_token": "t" * 32},
          "demo": {"demo": DemoPolicy(), "demo_password": "pw"}}[mode]
    with TestClient(create_app(tmp_path / "ws", max_concurrent=1, **kw)) as c:
        r = c.get("/llms.txt")
        assert r.status_code == 200
        assert r.headers["content-type"] == "text/plain; charset=utf-8"
        assert r.text.startswith("# mepd\n\n> ")
        assert MCP_HEADING not in r.text and "mcp:start" not in r.text
        if mode != "open":           # only this path opened: the API still needs the login
            assert c.get("/api/state").status_code == 401


def test_mcp_section_only_with_mcp():
    assert MCP_HEADING not in llms.render(mcp=False)
    text = llms.render(mcp=True, base_url="https://example.org/")
    assert MCP_HEADING in text and "https://example.org/mcp" in text
    assert "{base_url}" not in text and "<!--" not in text
    app = FastAPI()
    llms.install(app, mcp=True)
    r = TestClient(app).get("/llms.txt")
    assert r.status_code == 200 and MCP_HEADING in r.text and "http://testserver/mcp" in r.text
