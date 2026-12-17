#!/bin/bash
# What a new user does after `pip install mepd`, run on the installed wheel in a clean venv.
# Run from an empty directory with the venv active. Fails on the first step that does.
set -euo pipefail
step() { echo "::group::$1"; shift; "$@"; echo "::endgroup::"; }

printf '3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n' > water.xyz
step "mepd --help" mepd --help > /dev/null
step "bundled SLAPMapper" python -c "from mepd._vendor.slapmapper.aam import SlapAAM; print('ok')"
step "minimize at g-xTB" mepd optimize water.xyz -o opt

# The first command a new user runs: START END, piped (one line per stage), results in claisen/.
# SMOKE_CHANNELS=0 skips it (the macOS runner takes ~30 min for it; Linux runs it in ~4).
if [ "${SMOKE_CHANNELS:-1}" = 1 ]; then
  step "channels quickstart" mepd channels 'C=CCOC=C' 'O=CCCC=C' --n-conformers 3 -o claisen | tee channels.log
  grep -q "^✓ Channels" channels.log || { echo "no Channels stage line"; exit 1; }
  python -c "import json, sys; s = json.load(open('claisen/summary.json')); sys.exit(0 if s['channels'] else 'no channel found')"
fi

# A missing add-on stops before any calculation with exit code 2 and its install command.
printf 'engine_name = "mlip"\n\n[mlip_engine_kwds]\nmodel = "aimnet2"\n' > ml.toml
set +e; mepd optimize water.xyz -i ml.toml -o ml > ml.log 2>&1; rc=$?; set -e
cat ml.log
[ "$rc" = 2 ] && grep -q 'mepd\[ml\]' ml.log || { echo "expected exit 2 naming mepd[ml], got $rc"; exit 1; }

# The plain install holds no web app: `mepd web` names its add-on. Then the add-on is installed.
set +e; mepd web --no-open ws > noweb.log 2>&1; rc=$?; set -e
cat noweb.log
[ "$rc" = 1 ] && grep -q 'mepd\[web\]' noweb.log || { echo "expected exit 1 naming mepd[web], got $rc"; exit 1; }
python -c "import importlib.util as u, sys; sys.exit([m for m in ('fastapi', 'jax', 'sella', 'onnxruntime') if u.find_spec(m)] or 0)"
step "web add-on" pip install --quiet "$(ls "$GITHUB_WORKSPACE"/dist/*.whl)[web]"

step "web app starts" bash -c '
  mepd web --no-open --port 8899 ws > web.log 2>&1 & pid=$!
  for i in $(seq 60); do curl -sf -o /dev/null http://127.0.0.1:8899/ && break; sleep 1; done
  curl -sf -o /dev/null http://127.0.0.1:8899/; rc=$?; kill $pid; exit $rc'
echo "smoke test passed"
