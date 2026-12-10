"""ReShiki, the drawing editor behind Draw (mepd/reshiki.py, /vendor/reshiki/ and /api/reshiki in mepd.web.app):
the pinned package is used only when its sha512 matches, unpacked only when every member is a plain file under
package/, served only from its src/ and dist/ with the right media types and gzip, and never fetched by the demo.
Offline: tarballs are built here, and the download is faked."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import tarfile

import pytest
from fastapi.testclient import TestClient

import mepd.programs as programs
from mepd import reshiki


def _tarball(extra=(), *, skip=()) -> bytes:
    """A small stand-in for the npm package: every file mepd needs, under package/, plus `extra` members."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        def add(name, data: bytes):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        files = {rel: f"// {rel}\n".encode() for rel in reshiki.REQUIRED}
        files["dist/editor/reshiki_bg.wasm"] = b"\0asm" + b"editor" * 4000
        files["dist/worker/reshiki_web_worker_bg.wasm"] = b"\0asm" + b"worker" * 4000
        files["src/frame.html"] = b"<!doctype html><title>ReShiki editor</title>"
        files["dist/licenses/LICENSE-MIT"] = b"MIT License"
        files["dist/editor/reshiki.d.ts"] = b"export {};"
        files["package.json"] = b'{"name": "@ameyanagi/reshiki"}'
        for rel, data in files.items():
            if rel not in skip:
                add(f"package/{rel}", data)
        for info, data in extra:
            t.addfile(info, io.BytesIO(data) if data is not None else None)
    return buf.getvalue()


def _pin(monkeypatch, archive: bytes) -> None:
    monkeypatch.setattr(reshiki, "INTEGRITY", "sha512-" + base64.b64encode(hashlib.sha512(archive).digest()).decode())
    monkeypatch.setattr(reshiki, "DOWNLOAD_BYTES", len(archive))


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MEPD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("MEPD_RESHIKI_DIR", raising=False)
    monkeypatch.delenv("MEPD_NO_DOWNLOAD", raising=False)
    monkeypatch.setitem(reshiki._fetch, "running", False)
    monkeypatch.setitem(reshiki._fetch, "error", None)
    return tmp_path


def _write(tmp_path, archive: bytes, name="reshiki.tgz"):
    fp = tmp_path / name
    fp.write_bytes(archive)
    return fp


# ------------------------------------------------------------ assets
def test_the_pinned_package_installs_with_its_wasm_compressed(data, monkeypatch):
    archive = _tarball()
    _pin(monkeypatch, archive)
    assert reshiki.find() is None
    root = reshiki.install(_write(data, archive))
    assert root == reshiki.cache_dir() == data / "data" / "programs" / f"reshiki-{reshiki.VERSION}"
    assert reshiki.find() == root and (root / "src" / "embed.js").is_file() and (root / "package.json").is_file()
    for rel in reshiki.GZIPPED:
        assert gzip.decompress((root / (rel + ".gz")).read_bytes()) == (root / rel).read_bytes()
    assert sorted(p.name for p in root.parent.iterdir()) == [f".reshiki-{reshiki.VERSION}.lock", root.name]   # no leftovers


def test_a_package_with_another_hash_is_refused_before_unpacking(data, monkeypatch):
    archive = _tarball()
    _pin(monkeypatch, archive)
    other = _tarball(skip=("package.json",))
    with pytest.raises(reshiki.AssetError, match="does not match"):
        reshiki.install(_write(data, other))
    assert reshiki.find() is None and not reshiki.cache_dir().exists()


def test_the_real_pin_is_the_published_integrity():
    assert reshiki.INTEGRITY == ("sha512-5KMoDICbtoRIZpBuLdcrbc5KrKyVJzPy4VYMadNlLvY3qkzjLW4lNDnbkSn4E6E5rfO/FSoxkerHcqvht"
                                 "wduGQ==")
    assert reshiki.URL == "https://registry.npmjs.org/@ameyanagi/reshiki/-/reshiki-0.17.1.tgz"


def _member(name, kind=tarfile.REGTYPE, linkname=""):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    data = b"x" if kind == tarfile.REGTYPE else None
    info.size = len(data) if data else 0
    return info, data


@pytest.mark.parametrize("member, why", [
    (_member("/etc/evil"), "absolute"),
    (_member("package/../../evil.js"), "leaves the package"),
    (_member("package/src/../../../evil.js"), "leaves the package"),
    (_member("package/src/link.js", tarfile.SYMTYPE, "/etc/passwd"), "a link"),
    (_member("package/src/hard.js", tarfile.LNKTYPE, "package/src/embed.js"), "a link"),
    (_member("package/src/fifo", tarfile.FIFOTYPE), "not a regular file"),
    (_member("package/dev", tarfile.CHRTYPE), "not a regular file"),
    (_member("elsewhere/evil.js"), "outside package/"),
])
def test_unsafe_members_are_refused_and_nothing_is_written(data, monkeypatch, member, why):
    archive = _tarball(extra=[member])
    _pin(monkeypatch, archive)
    with pytest.raises(reshiki.AssetError, match=why):
        reshiki.install(_write(data, archive))
    assert reshiki.find() is None and not reshiki.cache_dir().exists()
    assert not (data / "evil.js").exists() and not (data.parent / "evil.js").exists()


def test_a_download_is_one_request_checked_and_refused_when_downloads_are_off(data, monkeypatch):
    archive = _tarball()
    _pin(monkeypatch, archive)
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(programs.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("MEPD_NO_DOWNLOAD", "1")
    with pytest.raises(reshiki.AssetError, match="MEPD_NO_DOWNLOAD"):
        reshiki.install()
    assert calls == [] and reshiki.status()["fetchable"] is False
    monkeypatch.delenv("MEPD_NO_DOWNLOAD")
    root = reshiki.install()
    assert calls == [reshiki.URL] and reshiki.find() == root
    assert reshiki.install() == root and len(calls) == 1          # found, not fetched again


def test_a_corrupt_download_is_refused(data, monkeypatch):
    _pin(monkeypatch, _tarball())
    monkeypatch.setattr(programs.urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(_tarball(skip=("package.json",))))
    with pytest.raises(reshiki.AssetError, match="does not match"):
        reshiki.install()
    assert reshiki.find() is None


def test_a_baked_in_copy_is_used_as_it_is(data, monkeypatch):
    archive = _tarball()
    _pin(monkeypatch, archive)
    baked = reshiki.build(_write(data, archive), data / "opt" / "reshiki" / reshiki.VERSION)
    monkeypatch.setenv("MEPD_RESHIKI_DIR", str(baked))
    assert reshiki.find() == baked and reshiki.install() == baked
    assert not reshiki.cache_dir().exists()                         # nothing copied or fetched


def test_the_resolver_serves_only_src_and_dist(data, monkeypatch, tmp_path):
    archive = _tarball()
    _pin(monkeypatch, archive)
    root = reshiki.install(_write(data, archive))
    (tmp_path / "secret.txt").write_text("no")
    (root / "src" / "out.js").symlink_to(tmp_path / "secret.txt")
    assert reshiki.resolve(root, "src/embed.js") == (root / "src" / "embed.js").resolve()
    assert reshiki.resolve(root, "dist/licenses/NOTICE") is not None
    for bad in ["package.json", "README.md", "src/../package.json", "src/../../secret.txt", "../secret.txt",
                "/etc/passwd", "src/./embed.js", "src//embed.js", "src/.hidden", "src/out.js", "src", "",
                "src\\..\\package.json", "dist/editor/../../package.json"]:
        assert reshiki.resolve(root, bad) is None, bad


# ------------------------------------------------------------ the web app
def _app(tmp_path, **kw):
    from mepd.web.app import create_app

    ws = tmp_path / "ws"
    (ws / "profiles").mkdir(parents=True, exist_ok=True)
    (ws / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    return create_app(ws, max_concurrent=1, **kw)


@pytest.fixture
def installed(data, monkeypatch):
    archive = _tarball()
    _pin(monkeypatch, archive)
    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(data / "state"))
    return reshiki.install(_write(data, archive))


def test_routes_serve_media_types_gzip_and_long_caching(installed, data):
    base = f"/vendor/reshiki/{reshiki.VERSION}"
    with TestClient(_app(data)) as c:
        st = c.get("/api/reshiki").json()
        assert st["available"] is True and st["version"] == reshiki.VERSION and st["fetching"] is False
        assert st["download_bytes"] > 0 and st["license"] == "MIT OR Apache-2.0" and "Ameyanagi" in st["authors"]
        r = c.get(f"{base}/src/embed.js")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
        assert "immutable" in r.headers["cache-control"] and r.headers["x-content-type-options"] == "nosniff"
        assert c.get(f"{base}/src/frame.html").headers["content-type"].startswith("text/html")
        assert c.get(f"{base}/dist/licenses/LICENSE").headers["content-type"].startswith("text/plain")
        assert c.get(f"{base}/dist/editor/reshiki.d.ts").headers["content-type"].startswith("text/plain")
        wasm = (installed / "dist/editor/reshiki_bg.wasm").read_bytes()
        r = c.get(f"{base}/dist/editor/reshiki_bg.wasm", headers={"Accept-Encoding": "gzip"})
        assert r.headers["content-type"] == "application/wasm" and r.headers["content-encoding"] == "gzip"
        assert r.headers["vary"] == "Accept-Encoding" and r.content == wasm       # (httpx decodes it)
        assert int(r.headers["content-length"]) == (installed / "dist/editor/reshiki_bg.wasm.gz").stat().st_size
        r = c.get(f"{base}/dist/editor/reshiki_bg.wasm", headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in r.headers and r.content == wasm and r.headers["content-type"] == "application/wasm"


def test_routes_refuse_paths_outside_src_and_dist(installed, data):
    base = f"/vendor/reshiki/{reshiki.VERSION}"
    with TestClient(_app(data)) as c:
        for bad in ["package.json", "README.md", "src/%2e%2e/package.json", "src/..%2fpackage.json",
                    "src/%2e%2e/%2e%2e/%2e%2e/etc/passwd", "%2fetc%2fpasswd", "src/.hidden", "dist"]:
            assert c.get(f"{base}/{bad}").status_code == 404, bad
        assert c.get("/vendor/reshiki/0.0.1/src/embed.js").status_code == 404      # only the pinned version
        assert c.get(f"{base}/src/embed.js").status_code == 200


def test_status_says_what_is_missing_and_a_fetch_starts_once(data, monkeypatch):
    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(data / "state"))
    started = []
    monkeypatch.setattr(reshiki, "start_fetch", lambda: started.append(1) or True)
    with TestClient(_app(data)) as c:
        st = c.get("/api/reshiki").json()
        assert st["available"] is False and st["fetchable"] is True
        assert c.get(f"/vendor/reshiki/{reshiki.VERSION}/src/embed.js").status_code == 404
        assert c.post("/api/reshiki/fetch").status_code == 200 and started == [1]
        monkeypatch.setenv("MEPD_NO_DOWNLOAD", "1")
        assert c.get("/api/reshiki").json()["fetchable"] is False
        assert c.post("/api/reshiki/fetch").status_code == 409 and started == [1]


def test_the_demo_never_fetches(data, monkeypatch):
    from mepd.web.app import create_app
    from mepd.web.demo import DemoPolicy

    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(data / "state"))
    monkeypatch.setattr(reshiki, "start_fetch", lambda: pytest.fail("the demo started a download"))
    monkeypatch.setattr(reshiki, "install", lambda *a, **k: pytest.fail("the demo started a download"))
    root = data / "demo"
    (root / "profiles").mkdir(parents=True)
    (root / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    with TestClient(create_app(root, demo=DemoPolicy()), follow_redirects=False) as c:
        c.get("/")                                               # an open demo makes the visitor here
        st = c.get("/api/reshiki").json()
        assert st["available"] is False and st["fetchable"] is False     # so the page hides Draw
        assert c.post("/api/reshiki/fetch").status_code == 403


def test_the_demo_serves_a_baked_in_copy(installed, data, monkeypatch):
    from mepd.web.app import create_app
    from mepd.web.demo import DemoPolicy

    root = data / "demo"
    (root / "profiles").mkdir(parents=True)
    (root / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    with TestClient(create_app(root, demo=DemoPolicy()), follow_redirects=False) as c:
        c.get("/")
        assert c.get("/api/reshiki").json()["available"] is True
        assert c.get(f"/vendor/reshiki/{reshiki.VERSION}/src/embed.js").status_code == 200


def test_files_are_behind_the_login(installed, data):
    with TestClient(_app(data, auth_token="t" * 32), follow_redirects=False) as c:
        assert c.get(f"/vendor/reshiki/{reshiki.VERSION}/src/embed.js").status_code == 401
        assert c.get("/api/reshiki").status_code == 401
        assert c.post("/api/reshiki/fetch").status_code == 401


def test_the_image_build_script_fetches_checks_and_unpacks(data, monkeypatch):
    """Dockerfile stage reshiki: `python -I mepd/reshiki.py --fetch DEST`, the same pin and checks."""
    import urllib.request

    archive = _tarball()
    _pin(monkeypatch, archive)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(archive))
    dest = data / "opt" / "reshiki" / reshiki.VERSION
    assert reshiki.main(["--fetch", str(dest)]) == 0 and reshiki.complete(dest)
    _pin(monkeypatch, b"another")
    with pytest.raises(reshiki.AssetError):
        reshiki.main(["--fetch", str(data / "opt" / "other")])
    assert not (data / "opt" / "other").exists()


def test_draw_has_its_own_address(data, monkeypatch):
    """/draw (like /channels) opens the app on the Draw tool, and the page and rail know it."""
    from pathlib import Path as P

    import mepd.web

    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(data / "state"))
    with TestClient(_app(data), follow_redirects=False) as c:
        r = c.get("/draw")
        assert r.status_code == 307 and r.headers["location"] == "/#/draw"
    js = P(mepd.web.__file__).resolve().parent / "static" / "js"
    rail = (js / "components" / "Rail.js").read_text()
    assert rail.index("key: 'draw'") < rail.index("key: 'channels'")
    assert "case 'draw': path = '/draw'" in (js / "store.js").read_text()
    page = (js / "components" / "DrawTool.js").read_text()
    for credit in ("Ameyanagi and contributors", "https://reshiki.com", "https://github.com/Ameyanagi/ReShiki",
                   "dist/licenses/LICENSE", "MIT OR Apache-2.0", "embedded unchanged"):
        assert credit in page, credit
    assert "ReShikiDraw" not in (js / "components" / "ChannelsSetup.js").read_text()     # one place to draw
    # Jan 2026-12-10: Draw opens mepd's own editor (Design); a button switches to ReShiki's and one switches back
    assert "<${DesignView} />" in page and "|| 'mepd'" in page
    assert ">ReShiki editor</button>" in page and ">mepd editor</button>" in page
