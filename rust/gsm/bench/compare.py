"""Run one GSM input (a molecularGSM work folder: inpfileq, scratch/initial0000.xyz, [scratch/ISOMERS0000],
[restart.xyz0000]) with the molecularGSM binary and with the Rust port, on the same mepd engine, and compare.

    python compare.py INPUT_DIR OUT_DIR [--binary ~/.local/opt/gsm/bin/gsm] [--stop-at-top] [--engine-pkl F]
                                        [--only cpp|rust] [--n-parallel N]

The binary runs as mepd runs it (engine server + ./grad.py over a socket); the Rust port in process. Each side's
work folder is left in OUT_DIR/{cpp,rust} (gsm.out, requests.log, stringfile.xyz0000, ...), and OUT_DIR/compare.json
holds: requests made, the first request where the two geometries differ, the final strings (energies, TS node,
barrier), the end marker, wall times and the time per gradient request outside the engine.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

INPUTS = ("inpfileq", "scratch/initial0000.xyz", "scratch/ISOMERS0000", "restart.xyz0000")


def load_engine(path: Path | None, n_parallel: int):
    if path is not None and path.exists():
        eng = pickle.load(open(path, "rb"))["engine"]
    else:
        from mepd.engines.gxtb import GXTBCalculator

        eng = GXTBCalculator(backend="axtb", n_threads=1)
    eng.n_parallel = n_parallel
    return eng


def template_node(xyz: Path):
    from mepd.nodes.node import StructureNode
    from qcdata import Structure

    text = xyz.read_text().splitlines()
    n = int(text[0])
    block = "\n".join([str(n), ""] + text[2:2 + n]) + "\n"
    return StructureNode(structure=Structure.from_xyz(block, charge=0, multiplicity=1))


class TimedEngine:
    """The engine with its time counted (to split a run's wall time into engine and the rest)."""

    def __init__(self, eng):
        self.eng, self.t, self.n = eng, 0.0, 0

    def compute_gradients(self, nodes):
        t0 = time.perf_counter()
        g = self.eng.compute_gradients(nodes)
        self.t += time.perf_counter() - t0
        self.n += len(nodes)
        return g

    def compute_energies(self, nodes):
        t0 = time.perf_counter()
        e = self.eng.compute_energies(nodes)
        self.t += time.perf_counter() - t0
        return e


def run_cpp(src: Path, work: Path, binary: str, engine, template, stop_at_top: bool) -> dict:
    from mepd.pathminimizers import gsm as gsm_mod
    from mepd.pathminimizers.segsm import _TopWatch

    if work.exists():
        shutil.rmtree(work)
    (work / "scratch").mkdir(parents=True)
    for name in INPUTS:
        if (src / name).exists():
            shutil.copy(src / name, work / name)
    # the engine server times its own engine calls: wrap compute in a timer written to engine_time
    with open(work / "engine.pkl", "wb") as fh:
        pickle.dump({"engine": engine, "template_node": template,
                     "e_reactant": float(engine.compute_energies([template])[0])}, fh)
    client = gsm_mod._compiled_grad_client()
    if client is not None:
        shutil.copyfile(client, work / "grad.py")
    else:
        (work / "grad.py").write_text(gsm_mod._python_grad_client_source())
    (work / "grad.py").chmod(0o755)
    server_src = gsm_mod._ENGINE_SERVER_SOURCE.replace(
        "    energy = float(engine.compute_energies([node])[0])\n",
        "    _t0 = __import__('time').perf_counter()\n    energy = float(engine.compute_energies([node])[0])\n").replace(
        "    gradient = np.asarray(engine.compute_gradients([node])[0], dtype=float)\n",
        "    gradient = np.asarray(engine.compute_gradients([node])[0], dtype=float)\n"
        "    open('engine_time', 'a').write(f'{__import__(\"time\").perf_counter() - _t0}\\n')\n")
    (work / "engine_server.py").write_text(server_src)
    server = subprocess.Popen([sys.executable, "engine_server.py"], cwd=work, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    while not (work / "engine.sock.ready").exists():
        if server.poll() is not None:
            raise RuntimeError("engine server died: " + server.stdout.read())
        time.sleep(0.01)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = time.perf_counter()
    watch = _TopWatch() if stop_at_top else None
    with open(work / "gsm.out", "w") as fh, open(work / "gsm.out", "r", errors="replace") as tail:
        cmd = [binary, "0", "1"]
        if stop_at_top and shutil.which("stdbuf"):
            cmd = [shutil.which("stdbuf"), "-oL"] + cmd
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(0.05)
            if watch is not None and not (work / "stop_now").exists() and watch.feed(tail.read()):
                (work / "stop_now").write_text("top")
        code = proc.returncode
    wall = time.perf_counter() - t0
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(work / "engine.sock"))
        s.sendall(b"__SHUTDOWN__")
        s.recv(64)
        s.close()
        server.wait(5)
    except Exception:
        server.kill()
    t_eng = sum(float(x) for x in (work / "engine_time").read_text().split()) if (work / "engine_time").exists() else 0.0
    return {"code": code, "wall_s": wall, "engine_s": t_eng}


def run_rust(src: Path, work: Path, engine, template, stop_at_top: bool) -> dict:
    from mepd.pathminimizers.gsm_rust import RustRun, files_from_workdir

    if work.exists():
        shutil.rmtree(work)
    (work / "scratch").mkdir(parents=True)
    timed = TimedEngine(engine)
    e0 = float(engine.compute_energies([template])[0])
    t0 = time.perf_counter()
    run = RustRun(timed, template, e0, files_from_workdir(src), stop_at_top=stop_at_top).start()
    run.join()
    wall = time.perf_counter() - t0
    out = run.result()
    for name in INPUTS:
        if (src / name).exists():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / name, work / name)
    run.write_workdir(work)
    return {"code": int(out["code"]), "why": out.get("why"), "wall_s": wall, "engine_s": timed.t,
            "batches": len(run.batches), "batch_sizes": [b[0] for b in run.batches]}


def requests(work: Path) -> list:
    fp = work / "requests.log"
    if not fp.exists():
        return []
    return [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]


def blocks(fp: Path) -> list:
    if not fp.exists():
        return []
    lines = fp.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        e = float(lines[i + 1])
        xyz = [[float(v) for v in r.split()[1:4]] for r in lines[i + 2:i + 2 + n]]
        out.append((e, np.array(xyz)))
        i += 2 + n
    return out


def rmsd(a, b):
    """Index-wise RMSD after a rigid fit (Kabsch), Angstrom."""
    p, q = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return float(np.sqrt(((p @ r.T - q) ** 2).sum(1).mean()))


def summary(work: Path) -> dict:
    out = (work / "gsm.out").read_text(errors="replace") if (work / "gsm.out").exists() else ""
    end = re.findall(r"opt_iters over[^\n]*?-(max_iter|XTS|TS|FL|diss growth|exit early|multi-step-exit)-", out)
    s = {"marker": end[-1] if end else None,
         "flags": [f for f in ("over the hill", "growth phase over", "Last node high energy", "Max'd out nodes",
                               "flatland!", "cannot add node") if f in out]}
    for name in ("stringfile.xyz0000", "scratch/stringfile.xyz0000g"):
        b = blocks(work / name)
        if b:
            e = [x[0] for x in b]
            top = int(np.argmax(e[1:]) + 1) if len(e) > 1 else 0
            s[name] = {"n": len(b), "E_kcal": [round(x, 2) for x in e], "top": top, "top_kcal": round(e[top], 2)}
    return s


def compare(a: Path, b: Path) -> dict:
    ra, rb = requests(a), requests(b)
    first = None
    for k, (x, y) in enumerate(zip(ra, rb)):
        dx = float(np.abs(np.array(x["xyz"]) - np.array(y["xyz"])).max())
        if x["node"] != y["node"] or dx > 1e-3:
            first = {"request": k + 1, "node_cpp": x["node"], "node_rust": y["node"], "max_dxyz_A": dx,
                     "dE_kcal": (y["E"] - x["E"]) * 627.5}
            break
    out = {"requests_cpp": len(ra), "requests_rust": len(rb), "first_divergence": first}
    for name in ("stringfile.xyz0000", "scratch/stringfile.xyz0000g"):
        ba, bb = blocks(a / name), blocks(b / name)
        if ba and bb and len(ba) == len(bb):
            out[name + " rmsd_A"] = [round(rmsd(x[1], y[1]), 3) for x, y in zip(ba, bb)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--binary", default=os.path.expanduser("~/.local/opt/gsm/bin/gsm"))
    ap.add_argument("--stop-at-top", action="store_true")
    ap.add_argument("--engine-pkl", type=Path, default=None)
    ap.add_argument("--only", choices=["cpp", "rust"], default=None)
    ap.add_argument("--n-parallel", type=int, default=1)
    ap.add_argument("--fresh-guess", action="store_true",
                    help="every g-xTB SCF from its own start guess (mepd's g-xTB engine starts from the last "
                         "geometry's wavefunction, so a node's energy depends on what was computed before it)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    engine = load_engine(a.engine_pkl or a.input / "engine.pkl", a.n_parallel)
    if a.fresh_guess:
        engine._axtb_settings = {**getattr(engine, "_axtb_settings", {}), "guess": "fresh"}
    template = template_node(a.input / "scratch" / "initial0000.xyz")
    res = {"input": str(a.input), "binary": a.binary, "stop_at_top": a.stop_at_top, "fresh_guess": a.fresh_guess}
    if a.only != "rust":
        res["cpp"] = run_cpp(a.input, a.out / "cpp", a.binary, engine, template, a.stop_at_top)
        res["cpp"].update(summary(a.out / "cpp"))
    old = a.out / "compare.json"
    if a.only == "rust" and old.exists() and "cpp" in json.loads(old.read_text()):
        res["cpp"] = json.loads(old.read_text())["cpp"]      # the binary's run from before (it does not change)
    if a.only != "cpp":
        res["rust"] = run_rust(a.input, a.out / "rust", engine, template, a.stop_at_top)
        res["rust"].update(summary(a.out / "rust"))
    if "cpp" in res and "rust" in res:
        res["compare"] = compare(a.out / "cpp", a.out / "rust")
    for side in ("cpp", "rust"):
        if side in res and not (side == "cpp" and a.only == "rust"):
            n = len(requests(a.out / side)) or 1
            r = res[side]
            r["requests"] = n
            r["overhead_ms_per_request"] = round(1000 * (r["wall_s"] - r["engine_s"]) / n, 2)
            r["engine_ms_per_request"] = round(1000 * r["engine_s"] / n, 2)
    (a.out / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
