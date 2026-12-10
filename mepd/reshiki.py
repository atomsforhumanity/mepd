"""ReShiki, the chemical drawing editor mepd's web app embeds to draw reactions.

ReShiki (https://reshiki.com, https://github.com/Ameyanagi/ReShiki) is made by
Ameyanagi and ReShiki contributors and released under MIT OR Apache-2.0. mepd
does not change it: it serves the published npm package `@ameyanagi/reshiki`
as it is, from its own origin (the editor's frame and workers must share the
page's origin), with the package's licence texts and NOTICE alongside.

The package is not a Python dependency (it is 24 MB of WebAssembly), so it is
found or fetched like g-xTB (mepd.programs):

1. $MEPD_RESHIKI_DIR, a folder holding the package's contents (the Docker
   image bakes it in at /opt/reshiki/<version>); never written to;
2. mepd's own copy under data_dir()/programs/reshiki-<version>;
3. else, when allowed, the pinned tarball from the npm registry, checked
   against its sha512 integrity before anything is unpacked.

Never fetched while MEPD_NO_DOWNLOAD is set, nor ever by the public demo
(mepd.web.app). `mepd reshiki setup` fetches it ahead of time.

This module uses only the standard library, so the image's build stage runs
it as a script (`python -I reshiki.py --fetch DEST`): the same pin, checks
and unpacking as mepd itself.
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

VERSION = "0.17.1"
PACKAGE = "@ameyanagi/reshiki"
URL = f"https://registry.npmjs.org/{PACKAGE}/-/reshiki-{VERSION}.tgz"
# npm's `dist.integrity`: the base64 of the tarball's binary SHA-512.
INTEGRITY = "sha512-5KMoDICbtoRIZpBuLdcrbc5KrKyVJzPy4VYMadNlLvY3qkzjLW4lNDnbkSn4E6E5rfO/FSoxkerHcqvhtwduGQ=="
DOWNLOAD_BYTES = 23_599_566
LICENSE = "MIT OR Apache-2.0"
AUTHORS = "Ameyanagi and ReShiki contributors"
HOMEPAGE = "https://reshiki.com"
REPOSITORY = "https://github.com/Ameyanagi/ReShiki"
ACKNOWLEDGEMENT = "Chemical structures and reaction schemes were drawn using ReShiki (https://reshiki.com/)."

# The folders the web app serves (the package's code and its dist/licenses); nothing else in it.
SERVED = ("src", "dist")
# Served gzip-compressed to browsers that accept it: 31 MB each, about 12 MB compressed.
GZIPPED = ("dist/editor/reshiki_bg.wasm", "dist/worker/reshiki_web_worker_bg.wasm")
REQUIRED = ("src/embed.js", "src/frame.html", "src/editor.js", "src/worker.js", *GZIPPED,
            "dist/editor/reshiki.js", "dist/worker/reshiki_web_worker.js",
            "dist/licenses/LICENSE", "dist/licenses/NOTICE")
LICENSE_FILES = ("LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "THIRD-PARTY-NOTICES.txt")
_PREFIX = "package"          # every member of an npm tarball sits under package/


class AssetError(RuntimeError):
    pass


def cache_dir() -> Path:
    """mepd's own copy, next to the g-xTB it fetches."""
    from mepd.programs import data_dir

    return data_dir() / "programs" / f"reshiki-{VERSION}"


def complete(root: Optional[Path]) -> bool:
    return root is not None and all((Path(root) / rel).is_file() for rel in REQUIRED)


def find() -> Optional[Path]:
    """The installed package's folder (src/, dist/), or None. Nothing is downloaded."""
    given = os.getenv("MEPD_RESHIKI_DIR")
    if given and complete(Path(given)):
        return Path(given)
    own = cache_dir()
    return own if complete(own) else None


def download_allowed() -> bool:
    return not os.getenv("MEPD_NO_DOWNLOAD")


def verify(archive: Path) -> None:
    """Raise AssetError unless `archive` is the pinned tarball (its sha512 integrity)."""
    algo, _, want = INTEGRITY.partition("-")
    h = hashlib.new(algo)
    with Path(archive).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    got = base64.b64encode(h.digest()).decode()
    if got != want:
        raise AssetError(f"the ReShiki package does not match its pinned {algo} ({got[:16]}…, expected "
                         f"{want[:16]}…); not used")


def _member_path(m: tarfile.TarInfo) -> Optional[PurePosixPath]:
    """The member's path inside the package (package/ stripped); AssetError for anything unsafe."""
    name = m.name
    if "\\" in name or "\0" in name:
        raise AssetError(f"refused archive member {name!r}: bad characters")
    p = PurePosixPath(name)
    if p.is_absolute() or name.startswith("/"):
        raise AssetError(f"refused archive member {name!r}: absolute path")
    if any(part == ".." for part in p.parts):
        raise AssetError(f"refused archive member {name!r}: leaves the package")
    if m.issym() or m.islnk():
        raise AssetError(f"refused archive member {name!r}: a link")
    if not (m.isfile() or m.isdir()):
        raise AssetError(f"refused archive member {name!r}: not a regular file")
    parts = [x for x in p.parts if x not in ("", ".")]
    if not parts or parts[0] != _PREFIX:
        raise AssetError(f"refused archive member {name!r}: outside {_PREFIX}/")
    rest = parts[1:]
    return PurePosixPath(*rest) if rest else None


def unpack(archive: Path, dest: Path) -> None:
    """Every member checked first (no absolute paths, no '..', no links or devices, all under package/), then
    written as plain files (mode 0644) into `dest`, which must not exist yet."""
    dest = Path(dest)
    with tarfile.open(archive, "r:gz") as t:
        members = t.getmembers()
        plan = [(m, _member_path(m)) for m in members]
        dest.mkdir(parents=True)
        for m, rel in plan:
            if rel is None:
                continue
            out = dest.joinpath(*rel.parts)
            if m.isdir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            src = t.extractfile(m)
            with out.open("xb") as fh:
                shutil.copyfileobj(src, fh)
            out.chmod(0o644)


def precompress(root: Path) -> None:
    """The two .wasm files also as .wasm.gz, served to browsers that accept gzip."""
    for rel in GZIPPED:
        src = Path(root) / rel
        tmp = src.with_name(src.name + ".gz.tmp")
        with src.open("rb") as fin, open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb",
                                                                         compresslevel=9, mtime=0) as gz:
            shutil.copyfileobj(fin, gz, 1 << 20)
        os.chmod(tmp, 0o644)
        os.replace(tmp, src.with_name(src.name + ".gz"))


def build(archive: Path, dest: Path) -> Path:
    """Verify `archive`, unpack it into a temporary folder beside `dest`, compress the .wasm, then rename it to
    `dest` in one step (a reader sees all of it or none). Returns `dest`."""
    verify(archive)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as tmp:
        staged = Path(tmp) / "pkg"
        unpack(archive, staged)
        if not all((staged / rel).is_file() for rel in REQUIRED if not rel.endswith(".gz")):
            raise AssetError("the ReShiki package lacks files mepd needs")
        precompress(staged)
        try:
            staged.rename(dest)
        except OSError:
            if not complete(dest):      # not another process that finished first
                raise
    return dest


@contextlib.contextmanager
def _locked(path: Path):
    """One fetch at a time across processes (and threads, via _THREAD_LOCK)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCK, open(path, "a+b") as fh:
        try:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
        except ImportError:            # Windows
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_UN)
            except ImportError:
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


_THREAD_LOCK = threading.Lock()


def install(archive: Optional[Path] = None, say: Optional[Callable[[str], None]] = None) -> Path:
    """mepd's own copy: found, or made from `archive` (a tarball already here) or, if downloads are allowed,
    from the npm registry. Returns its folder."""
    found = find()
    if found is not None:
        return found
    if archive is None and not download_allowed():
        raise AssetError("ReShiki is not installed and MEPD_NO_DOWNLOAD is set")
    target = cache_dir()
    with _locked(target.parent / f".reshiki-{VERSION}.lock"):
        if complete(target):
            return target
        if target.exists():             # a leftover from an interrupted copy
            shutil.rmtree(target)
        if archive is not None:
            return build(Path(archive), target)
        from mepd.programs import download

        if say:
            say(f"Downloading ReShiki {VERSION} ({DOWNLOAD_BYTES / 1e6:.0f} MB, once) from {URL}")
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".reshiki-dl-") as tmp:
            fp = Path(tmp) / f"reshiki-{VERSION}.tgz"
            try:
                download(URL, fp, timeout=600, max_bytes=DOWNLOAD_BYTES)
            except Exception as exc:
                raise AssetError(f"could not download ReShiki ({type(exc).__name__}: {exc})") from exc
            return build(fp, target)


# ---------------------------------------------------------------- the web app's background fetch
_fetch = {"running": False, "error": None}
_fetch_lock = threading.Lock()


def status(fetch_allowed: bool = True) -> dict:
    running = _fetch["running"]          # read first: a fetch that ends meanwhile then shows as available
    root = find()
    return {"version": VERSION, "available": root is not None, "fetching": running and root is None,
            "fetchable": root is None and fetch_allowed and download_allowed(), "error": _fetch["error"],
            "download_bytes": DOWNLOAD_BYTES, "license": LICENSE, "authors": AUTHORS,
            "homepage": HOMEPAGE, "repository": REPOSITORY}


def start_fetch() -> bool:
    """Fetch in a background thread, once at a time; False if one is already running."""
    with _fetch_lock:
        if _fetch["running"]:
            return False
        _fetch.update(running=True, error=None)

    def run():
        try:
            install()
        except Exception as exc:  # reported by status()
            _fetch["error"] = str(exc)
        finally:
            _fetch["running"] = False

    threading.Thread(target=run, name="reshiki-fetch", daemon=True).start()
    return True


# ---------------------------------------------------------------- serving
MEDIA_TYPES = {".js": "text/javascript; charset=utf-8", ".html": "text/html; charset=utf-8",
               ".wasm": "application/wasm", ".json": "application/json", ".txt": "text/plain; charset=utf-8",
               ".ts": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8"}


def media_type(rel: str) -> str:
    name = PurePosixPath(rel).name
    if name in LICENSE_FILES:
        return "text/plain; charset=utf-8"
    return MEDIA_TYPES.get(PurePosixPath(rel).suffix, "application/octet-stream")


def resolve(root: Path, rel: str) -> Optional[Path]:
    """The file `rel` names inside root/src or root/dist, or None: no other folder, no '..', no hidden or
    absolute parts, nothing that resolves outside (a link)."""
    if not rel or "\\" in rel or "\0" in rel or rel.startswith("/"):
        return None
    parts = rel.split("/")
    if parts[0] not in SERVED or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return None
    base = (Path(root) / parts[0]).resolve()
    fp = (Path(root) / rel).resolve()
    if not fp.is_relative_to(base) or not fp.is_file():
        return None
    return fp


def main(argv: Optional[list] = None) -> int:
    """python -I reshiki.py ARCHIVE DEST    verify the tarball, unpack it into DEST, compress the .wasm
    python -I reshiki.py --fetch DEST      the same from the pinned URL (the Docker image's build)"""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(main.__doc__, file=sys.stderr)
        return 2
    if args[0] == "--fetch":
        import urllib.request

        dest = Path(args[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            fp = Path(tmp) / f"reshiki-{VERSION}.tgz"
            with urllib.request.urlopen(URL, timeout=600) as r, fp.open("wb") as fh:
                while chunk := r.read(1 << 20):
                    if fh.tell() + len(chunk) > DOWNLOAD_BYTES:
                        raise AssetError(f"{URL} is larger than the pinned {DOWNLOAD_BYTES} bytes")
                    fh.write(chunk)
            build(fp, dest)
    else:
        dest = build(Path(args[0]), Path(args[1]))
    print(f"ReShiki {VERSION} ({LICENSE}, {AUTHORS}) in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
