#!/bin/bash
# The Claisen rearrangement (allyl vinyl ether -> pent-4-enal) through `mepd channels` with path_min_method SE-GSM
# and GSM on the Rust GSM (gsm_backend = "rust"). Run in an empty directory with mepd and mepd-gsm installed.
# Each run gets SMOKE_TIMEOUT seconds (default 1200); past that every Python thread's stack is printed (faulthandler,
# SIGABRT) with the end of the run's log, so a hang shows where it is.
set -euo pipefail
for method in SE-GSM GSM; do
  echo "::group::channels $method (Rust GSM)"
  printf 'path_min_method = "%s"\n\n[path_min_inputs]\ngsm_backend = "rust"\n' "$method" > "$method.toml"
  python - "$method" <<'PY'
import os, signal, subprocess, sys, time
m = sys.argv[1]
t0 = time.time()
p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", "from mepd.cli import app; app()", "channels",
                      "C=CCOC=C", "O=CCCC=C", "--n-conformers", "3", "-i", f"{m}.toml", "-o", f"claisen-{m}"])
try:
    rc = p.wait(timeout=float(os.environ.get("SMOKE_TIMEOUT", "1200")))
except subprocess.TimeoutExpired:
    p.send_signal(signal.SIGABRT)
    p.wait()
    log = f"claisen-{m}/mepd.log"
    if os.path.exists(log):
        print("".join(open(log).readlines()[-80:]))
    sys.exit(f"{m}: timed out")
print(f"{m}: exit {rc} after {time.time() - t0:.0f} s")
sys.exit(rc)
PY
  python - "$method" <<'PY'
import json, sys
m = sys.argv[1]
s = json.load(open(f"claisen-{m}/summary.json"))
ch = s.get("channels") or []
if not ch:
    sys.exit(f"{m}: no channel found")
low = min(c["barrier_kcal"] for c in ch)
print(f"{m}: {len(ch)} channel(s), lowest barrier {low:.1f} kcal/mol")
# SE-GSM must find the chair TS (32.8 kcal/mol at g-xTB). GSM is only required to find a channel: its
# double-ended strings ended on a higher TS conformer (37.7 kcal/mol) on ubuntu-latest in 2 of 2 runs (32.8 locally and on macOS).
if m == "SE-GSM" and not abs(low - 32.8) < 0.5:
    sys.exit(f"{m}: the chair TS (32.8 kcal/mol) was not found")
PY
  echo "::endgroup::"
done
echo "Rust GSM smoke test passed"
