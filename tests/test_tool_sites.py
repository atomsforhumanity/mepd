"""The site as separate tools (Rail.js, Home.js, tools.js): each tool's own address opens the app on it, for
anyone, and nothing it links to is missing."""
import re
from pathlib import Path

from fastapi.testclient import TestClient

import mepd.web
from mepd.web.app import create_app

STATIC = Path(mepd.web.__file__).resolve().parent / "static"   # (the installed package's, as in the image)


def _ws(tmp_path, name="ws"):
    ws = tmp_path / name
    (ws / "profiles").mkdir(parents=True)
    (ws / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    return ws


def test_a_tools_address_opens_the_app_on_that_tool(tmp_path):
    with TestClient(create_app(_ws(tmp_path)), follow_redirects=False) as c:
        for path in ("/channels", "/nanoreactor", "/networks"):
            r = c.get(path)
            assert r.status_code == 307 and r.headers["location"] == f"/#{path}"
        # a reaction in the address reaches the page (the paper can print one)
        r = c.get("/channels", params={"rx": "C=CCOC=C>>C=CCCC=O"})
        assert r.headers["location"].startswith("/#/channels?rx=")
        assert "C%3DCCOC%3DC%3E%3EC%3DCCCC%3DO" in r.headers["location"]


def test_tool_addresses_are_open_in_the_demo_and_make_nobody(tmp_path):
    from mepd.web.demo import DemoPolicy

    root = _ws(tmp_path, "demo")
    with TestClient(create_app(root, demo=DemoPolicy(limit_compute=True, max_atoms=10)), follow_redirects=False) as c:
        r = c.get("/channels")
        assert r.status_code == 307 and r.headers["location"] == "/#/channels"
        assert "set-cookie" not in r.headers                     # the page it lands on makes the visitor
        assert not (root / "visitors").exists() or not list((root / "visitors").iterdir())


def test_tool_addresses_lead_to_the_login_with_a_token(tmp_path):
    with TestClient(create_app(_ws(tmp_path), auth_token="t" * 32), follow_redirects=False) as c:
        assert c.get("/nanoreactor").headers["location"] == "/#/nanoreactor"
        assert "access token" in c.get("/").text                # where the redirect lands: the login page
        assert c.get("/api/state").status_code == 401


def test_every_picture_and_stylesheet_the_pages_name_is_shipped():
    named = set(re.findall(r'href="/static/([^"]+\.css)"', (STATIC / "index.html").read_text()))
    for js in (STATIC / "js").rglob("*.js"):
        named |= set(re.findall(r"/static/(img/[\w.-]+\.(?:webp|png|svg|jpg))", js.read_text()))
    assert {"tools.css", "img/home-channels.webp", "img/home-nanoreactor.webp"} <= named
    missing = sorted(p for p in named if not (STATIC / p).is_file())
    assert not missing, missing
