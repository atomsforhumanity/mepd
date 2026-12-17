#!/bin/bash
# The Claisen rearrangement (allyl vinyl ether -> pent-4-enal) through `mepd channels` with path_min_method SE-GSM
# and GSM on the Rust GSM (gsm_backend = "rust"). Run in an empty directory with mepd and mepd-gsm installed.
set -euo pipefail
for method in SE-GSM GSM; do
  echo "::group::channels $method (Rust GSM)"
  printf 'path_min_method = "%s"\n\n[path_min_inputs]\ngsm_backend = "rust"\n' "$method" > "$method.toml"
  mepd channels 'C=CCOC=C' 'O=CCCC=C' --n-conformers 3 -i "$method.toml" -o "claisen-$method" | tee "$method.log"
  python - "$method" <<'PY'
import json, sys
m = sys.argv[1]
s = json.load(open(f"claisen-{m}/summary.json"))
ch = s.get("channels") or []
if not ch:
    sys.exit(f"{m}: no channel found")
print(f"{m}: {len(ch)} channel(s)")
PY
  echo "::endgroup::"
done
echo "Rust GSM smoke test passed"
