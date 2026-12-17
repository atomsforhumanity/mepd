# mepd

mepd finds reaction paths. Give it two structures or a reaction SMILES and it finds the elementary
steps between them, optimizes each transition state and runs the IRC that shows the TS connects
them. It also samples conformer channels, grows reaction networks, runs a nanoreactor, and runs
QM/MM in solvent or in proteins. `mepd web` does all of this in the browser.

## Installation

```bash
pip install mepd
mepd --help
```

This is the default install, about 1 GB on disk. It runs `mepd channels`, path searches, TS
optimization and IRC, networks and the nanoreactor, at g-xTB or GFN2-xTB.
No QM program needs installing: on Linux x86_64 g-xTB runs in process (axtb); elsewhere mepd
downloads the official g-xTB program the first time it is needed.

Python 3.11 to 3.14, on Linux or on a Mac with Apple silicon; on Windows, use WSL. Each release is
installed and run on Linux (Python 3.11 to 3.14) and macOS (3.12) before it is published. On Linux
x86_64 with Python 3.12 and glibc 2.39 or newer everything installs from wheels; elsewhere one
dependency, pynauty, compiles from source and needs a C compiler. On a Mac, first run
`xcode-select --install` (the compiler) and `brew install gcc` (GCC's runtime library, which the
g-xTB program needs). The program is much
slower than axtb (on GitHub's 3-core macOS runner, `mepd channels 'C=CCOC=C' 'O=CCCC=C' --n-conformers 3`
takes 33 to 49 minutes with it and under 5 with axtb): with a Rust toolchain (`rustup`),
`pip install "axtb<0.2"` builds axtb in about 2 minutes and mepd then uses it.

Add-ons, when you need them:

| Add-on | Adds | Size |
|---|---|---|
| `web` | The browser app, `mepd web` | 10 MB |
| `retro` | Template retrosynthesis, `mepd retro` (rdchiral, ONNX Runtime) | 75 MB |
| `sella` | Sella for TS searches and IRCs through ASE (g-xTB uses qcopt) | 330 MB (JAX) |
| `ml` | Machine-learned potentials (UMA, AIMNet2, ANI) and ReactionT5 retrosynthesis | about 3 GB (PyTorch) |
| `qmmm` | QM/MM with OpenMM, protein docking (Vina) and preparation (PDBFixer) | 25 MB; Vina builds from source on macOS, see below |
| `viz` | Plots and 3D views in notebooks | 30 MB |
| `all` | Everything | |

```bash
pip install "mepd[web]"
```

A command that needs an add-on you don't have stops before any calculation and gives its install command.

pip takes the newest releases of mepd's dependencies, not the versions mepd is tested with
(`uv.lock`), and that can change results. On 2026-12-09 a Claisen channel search with three
conformers per end found 2 channels with them against 4 at the tested versions, because RDKit 2026.9
draws different conformers; one of its searches also reached a step that returns the same molecule,
which mepd counts as failed. For the tested versions,
install from a clone with uv (below).

To work on mepd, clone it and use [uv](https://docs.astral.sh/uv/). A plain `uv sync` installs
everything from the lockfile, every add-on included, and `uv run` keeps it that way:

```bash
git clone https://github.com/atomsforhumanity/mepd.git
cd mepd
uv sync
uv run pytest
```

Orb and MACE models can't share an environment with FAIR-Chem, so each goes in an environment of
its own (see `docs/mlip.md`).

### macOS on Apple Silicon: building `vina`

The `qmmm` add-on's docking uses AutoDock Vina, which has no arm64 macOS wheel on PyPI, so it is built
from source and needs Boost and SWIG. Its build only looks for Boost in a conda env or
`/usr/local`, and it compiles as C++11 while Homebrew's Boost needs C++14. To build it against
Homebrew's Boost:

```bash
brew install boost swig
cat > /tmp/cxx14 <<'EOF'
#!/bin/bash
args=(); for a in "$@"; do [[ $a == -std=c++11 ]] && a=-std=c++14; args+=("$a"); done
exec /usr/bin/clang++ "${args[@]}"
EOF
chmod +x /tmp/cxx14
CC=/tmp/cxx14 CXX=/tmp/cxx14 CONDA_DEFAULT_ENV=homebrew CONDA_PREFIX=/opt/homebrew uv sync
```

uv caches the built wheel, so later syncs need none of this until the cache is cleared or the
`vina` version changes.

## First run

```bash
mepd channels 'C=CCOC=C' 'O=CCCC=C'      # START END: each an xyz file or a SMILES string
```

The terminal shows each stage of the search as it runs (endpoints, conformers, pairs, path
searches, transition states, channels), each with a checkmark and what it found once it is done,
then the channels it found with their barriers. The results go to a folder named after the reaction
(here `C5H8O_to_C5H8O/`):

| File | What it holds |
|---|---|
| `report.html` | the reaction report, for a browser |
| `summary.json` | what was found, for scripts and agents |
| `channels/channel_<k>/` | each channel's `ts.xyz` and `irc.xyz` |
| `mepd.log` | everything the run printed |

Running the same command again continues in that folder; `-o` names another. An AI agent can run
it the same way: piped, each stage prints one plain line, and `summary.json` holds the results.

`--stream-results` (also on `mepd deep-channels`) opens a window that follows the run: the species
found so far, the steps joining them, the path searches running and the best route, redrawn every
2 s from the run's folder. The window is `stream.html` in the results folder; once the run ends it
opens there as a replay.

## Quick Start

```python
import mepd

eng = mepd.engine("gxtb")
reactant, product = mepd.optimize([mepd.load("start.xyz"), mepd.load("end.xyz")], eng)
path = mepd.interpolate(reactant, product, nimages=12)
mepd.energies(path.nodes, eng)
ts = mepd.find_ts(path.get_ts_node(), eng)
if mepd.connects(mepd.irc(ts, eng), reactant, product):
    print(f"barrier {mepd.barrier_kcal(ts, reactant, eng):.1f} kcal/mol")
```

The [Python API](https://github.com/atomsforhumanity/mepd/blob/main/docs/python-api.md) lists every public function, the units and
error conventions, and how to add to it. A path minimizer can also be driven
directly, e.g. NEB:

```python
from mepd import Chain, ChainInputs, NEB, NEBInputs, StructureNode
from mepd.engines.qccompute import QCComputeEngine
from mepd.optimizers.cg import ConjugateGradient
import mepd.chainhelpers as ch
from qcdata import Structure

start = Structure.open("start.xyz")
end = Structure.open("end.xyz")

engine = QCComputeEngine(compute_program="chemcloud")

start_node = StructureNode(structure=start)
end_node = StructureNode(structure=end)
start_opt = engine.compute_geometry_optimization(start_node)[-1]
end_opt = engine.compute_geometry_optimization(end_node)[-1]

chain = Chain.model_validate({
    "nodes": [start_opt, end_opt],
    "parameters": ChainInputs(k=0.1, delta_k=0.09),
})
initial_chain = ch.run_geodesic(chain, nimages=15)

neb = NEB(
    initial_chain=initial_chain,
    parameters=NEBInputs(v=True),
    optimizer=ConjugateGradient(timestep=0.5),
    engine=engine,
)
result = neb.optimize_chain()
```

## CLI

The public CLI exposes path minimization and NEB refinement commands:

```bash
mepd run --start start.xyz --end end.xyz --inputs inputs.toml
mepd channels --reaction "CC(=O)C>>CC(O)=C" --inputs inputs.toml   # both ends as one reaction SMILES
mepd init --output inputs.toml
```

Use the Python API for lower-level NEB, MLPGI, MSMEP, and elementary-step workflows.

### FSM-TS: freezing string with a TS check

`path_min_method = "FSM-TS"` uses the freezing string method's quick path for each pair and asks
its TS whether the pair is one elementary step:

1. FSM grows a path between the two ends.
2. The path's highest image is optimized to a TS.
3. Pseudo-IRC: one Hessian at the TS, a push both ways along its imaginary mode, and a
   minimization of each side.
4. If the two minima are the two ends, the pair is an elementary step, and its path ends as
   [reactant, converged TS, product], so `--use-tsopt`, `mepd channels` and the web app start from
   that TS. If a minimum is a new species, MSMEP splits there.
5. If both sides fall to the same end (the TS belongs to some other motion), the TS search fails,
   or what it found is not a TS (no imaginary frequency, or more than one), the TS is discarded and
   that pair is searched again with NEB.

Its `[path_min_inputs]` are FSM's plus `pseudo_irc_amplitude` (bohr, default 0.3),
`pseudo_irc_hessian` (`auto`: from gradients for g-xTB), `neb_fallback` and `neb_inputs` (NEB
settings for the fallback). `tree/tree.json` records, per pair, what the pseudo-IRC found and why
a pair fell back to NEB.

## Web interface

```bash
uv sync                      # in a clone, see Installation
mepd web my_workspace
```

A browser UI over the same commands. You build a structure library and reaction graph from SMILES,
XYZ or earlier results. You then run TS searches, channel sampling, Hessian exploration or all-pairs
networks on any selection of structures and edges. Jobs are queued, streamed live, resumable, and
their results can be pulled back into the graph. See [docs/web.md](https://github.com/atomsforhumanity/mepd/blob/main/docs/web.md).

### Third-party: ReShiki

The web app's **Draw** tool embeds [ReShiki](https://reshiki.com)
([source](https://github.com/Ameyanagi/ReShiki)), a chemical drawing editor by Ameyanagi and ReShiki
contributors, licensed MIT OR Apache-2.0. mepd does not change it: it serves the published npm package
`@ameyanagi/reshiki` 0.17.1 as it is, with its licence texts and NOTICE (`dist/licenses/`). The Docker
image includes it; elsewhere the server downloads it once, checked against its pinned SHA-512, into mepd's
data folder (`mepd reshiki setup` does so ahead of time; `MEPD_NO_DOWNLOAD=1` turns that off). See the
manual page `/manual/reshiki`. ReShiki's suggested acknowledgement: "Chemical structures and reaction
schemes were drawn using ReShiki (https://reshiki.com/)."

## Questions

Questions and bug reports: [GitHub issues](https://github.com/atomsforhumanity/mepd/issues).
