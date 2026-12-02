# syntax=docker/dockerfile:1.7
#
# The full mepd web app in one image: the Python package with every extra the
# web app uses (`uv sync`, from uv.lock), plus the programs it runs that are
# not Python packages, plus the model weights and data it would otherwise
# download on first use.
#
#   docker build -t mepd .
#   docker run --rm -p 8765:8765 -v mepd-data:/data -e MEPD_DEMO_PASSWORD=... mepd
#
# See deploy/docker/README.md for what is inside, the build arguments, and
# how to run it (demo vs full mode, GPUs, the gated FAIR-Chem models).
#
# Stages (independent ones build in parallel):
#   conda     micromamba envs from conda-forge: CREST/xtb/packmol, Psi4, MKL
#   gsm       molecularGSM compiled with its ASE backend (not on conda-forge)
#   gxtb      the g-xTB release build, checksum-verified
#   xtb       the official xtb 6.7.1 release, checksum-verified: mepd's GFN-xTB
#             (solvation). The g-xTB build's CPCM-X gives other values (HCN in
#             hexane +0.5 vs -2.2 kcal/mol) and conda-forge's ignores the solvent.
#   pybase    uv and its managed Pythons (3.12 for mepd, 3.11 for AiZynthFinder)
#   axtb      axtb's source at AXTB_COMMIT and the Rust toolchain (for linus's
#             DFT-D4); the axtb wheel itself only with AXTB_WHEEL=source.
#             Empty with AXTB_COMMIT=
#   linus     the linus wheel (DFT in process: the web's default steering
#             level), built from source against the axtb above; empty
#             without LINUS_COMMIT or the linus_deploy_key secret
#   retro     retrosynthesis data (deploy/docker/retro-data.txt, from our mirror
#             or Zenodo/figshare) and AiZynthFinder's env. Depends only on
#             pybase, the manifest and mepd/retro/{data,aizynth,stock}.py.
#   deps      a Python venv with mepd's locked dependencies, not mepd itself
#   dftenv    a second venv, /opt/dft/venv: linus with qcopt on the final qc*
#             releases (deploy/dft-env/uv.lock), for DFT steps outside mepd
#   stock     the retrosynthesis stocks' lookup indexes (ZINC: 80 MB)
#   models    AIMNet2 and ANI-2x weights; needs the deps to load
#             the models, but not mepd's code
#   uma       FAIR-Chem UMA weights (gated: needs a Hugging Face token); on
#             pybase, so uv.lock changes don't download or push them again
#   reactiont5  ReactionT5's models (public), likewise on pybase
#   runtime   the final image; mepd's own code is its last, small layer
#
# For CI, keep every stage's layers between runs (BuildKit `mode=max`
# cache, e.g. type=registry), so retro and models are downloaded only when
# their inputs change.

ARG UBUNTU_IMAGE=ubuntu:26.04
ARG MICROMAMBA_IMAGE=mambaorg/micromamba:2.3.3
# uv: the glibc build of this release, checksum-verified (stage `uv`).
ARG UV_VERSION=0.9.5
ARG UV_SHA256=2cf10babba653310606f8b49876cfb679928669e7ddaa1fb41fb00ce73e64f66
# The FAIR-Chem models baked in (stage `uma`). They are gated on Hugging Face,
# so a build needs a token of an account with access, as a build secret:
#   docker build --secret id=hf_token,env=HF_TOKEN -t mepd .
# `--build-arg FAIRCHEM_MODELS=` builds without them.
ARG FAIRCHEM_MODELS=""
# axtb (github.com/atomsforhumanity/axtb, AFH's Rust g-xTB 2.0.1) for
# [gxtb_engine_kwds] backend = "axtb". AXTB_WHEEL says which axtb the image runs:
#   lock    (default) the wheel uv.lock pins (axtb 0.1.2 from PyPI), the same file
#           every `uv sync` installs, so the image and a local checkout run one binary;
#   source  a wheel built here from AXTB_COMMIT, installed over the locked one.
# AXTB_COMMIT is also the axtb source linus's DFT-D4 is built against, and the image
# records it (MEPD_AXTB_COMMIT). Pinned to v0.1.2 (675f523) here and in CI until mepd
# takes the new qc* stack: axtb main (0.2.0) is built for the final qc* releases,
# which mepd's lock doesn't have yet. With the pin empty, CI follows axtb's main.
# `--build-arg AXTB_COMMIT=` skips the source (and so linus); the locked wheel stays.
ARG AXTB_COMMIT=675f523e4eb3baf49ad0d90d5ccddf4de6b8677f
ARG AXTB_WHEEL=lock
# linus (github.com/atomsforhumanity/linus-develop, private: AFH's in-process DFT), the
# web's default steering level. Followed at main like axtb: CI passes main's
# commit and read access as a build secret: a read-only deploy key
# (`linus_deploy_key`) or a token that can read the repository (`linus_token`).
# Without either, the image is built without linus (steering then defaults to
# none, as before).
ARG LINUS_COMMIT=

FROM ${MICROMAMBA_IMAGE} AS micromamba
# uv, the release's glibc build rather than the static musl binary of the ghcr.io/astral-sh/uv
# image. musl's resolver stops at a search domain that answers SERVFAIL (EAI_AGAIN), where glibc's
# goes on to the next name; the afh cluster's build pods search a Tailscale domain that answers
# SERVFAIL, so there the musl uv could resolve neither github.com nor PyPI (2026-11-25), while
# apt, curl and git did.
FROM ${UBUNTU_IMAGE} AS uv
ARG UV_VERSION
ARG UV_SHA256
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL -o /tmp/uv.tar.gz \
      "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
 && echo "${UV_SHA256}  /tmp/uv.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/uv.tar.gz -C /tmp \
 && install -m 755 /tmp/uv-x86_64-unknown-linux-gnu/uv /uv \
 && rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu \
 && /uv --version

# --------------------------------------------------------------------- conda
FROM ${UBUNTU_IMAGE} AS conda
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
# CREST and xtb (CREST msreact, conformers, docking, solvation, GFN-FF QM/MM)
# and Packmol (complex building). Only their executables go on PATH, so this
# env's own libraries never shadow anything else. Packmol stays on 20.15: a
# seeded packing differs between versions, and with 21.x the rebuilt product
# of tests/test_reaction_smiles.py's proline aldol comes out stereo-inverted.
RUN micromamba create -y -p /opt/tools -c conda-forge crest=3.0.2 xtb=6.7.1 packmol=20.15.3 \
 && micromamba clean -afy
# Psi4 runs as a worker process in its own Python (MEPD_PSI4_PYTHON): it is
# distributed through conda-forge only, so it cannot live in mepd's venv.
RUN micromamba create -y -p /opt/psi4 -c conda-forge psi4=1.11 python=3.12 \
 && micromamba clean -afy
# MKL for molecularGSM, which includes <mkl.h> on Linux. The GSM binary is
# installed into this env and loads MKL from it at run time (rpath).
RUN micromamba create -y -p /opt/gsm -c conda-forge mkl-devel=2025.3.1 \
 && micromamba clean -afy

# ----------------------------------------------------------------------- gsm
FROM conda AS gsm
ARG GSM_REPO=https://github.com/ZimmermanGroup/molecularGSM.git
ARG GSM_COMMIT=cd668e0cc1c8b6c40ee9f8f2fa0fd1b1294de774
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git \
 && rm -rf /var/lib/apt/lists/*
# -DGSM_ENABLE_ASE=1: GSM asks mepd for energies/gradients through the
# ./grad.py helper mepd writes (mepd/pathminimizers/gsm.py). Sequential MKL:
# results do not depend on thread count. This is the upstream code, not
# mepd's patched build, so GSM's early_stop_on_minima is unavailable (mepd
# warns and runs GSM to the end).
RUN git clone -q "$GSM_REPO" /src/gsm \
 && git -C /src/gsm checkout -q "$GSM_COMMIT" \
 && MKLROOT=/opt/gsm cmake -S /src/gsm -B /src/gsm/build \
      -DCMAKE_BUILD_TYPE=Release -DGSM_ENABLE_ASE=1 \
      -DBLA_VENDOR=Intel10_64lp_seq -DCMAKE_PREFIX_PATH=/opt/gsm \
      -DCMAKE_INSTALL_PREFIX=/opt/gsm -DCMAKE_INSTALL_RPATH=/opt/gsm/lib \
 && cmake --build /src/gsm/build -j"$(nproc)" \
 && cmake --install /src/gsm/build \
 && /opt/gsm/bin/gsm 2>&1 | head -3 || true
# Keep only what the binary loads: drop headers, static and cluster/GPU MKL libs.
RUN rm -rf /opt/gsm/include /opt/gsm/conda-meta /opt/gsm/share/doc \
 && find /opt/gsm/lib \( -name '*.a' -o -name 'libmkl_sycl*' -o -name 'libmkl_blacs*' \
      -o -name 'libmkl_scalapack*' -o -name 'libmkl_cdft*' -o -name 'libmkl_*ilp64*' \) -delete \
 && test -x /opt/gsm/bin/gsm

# ---------------------------------------------------------------------- gxtb
FROM ${UBUNTU_IMAGE} AS gxtb
# The same build mepd downloads itself on first use (mepd/programs.py).
ARG GXTB_URL=https://github.com/grimme-lab/g-xtb/releases/download/v2.0.1/xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz
ARG GXTB_SHA256=cdfb81164f8d3300fc451dbbf2414528b533e71f7a30ec824b564cd30d6d9e5c
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates xz-utils \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/gxtb.tar.xz "$GXTB_URL" \
 && echo "$GXTB_SHA256  /tmp/gxtb.tar.xz" | sha256sum -c - \
 && mkdir /opt/gxtb && tar -xJf /tmp/gxtb.tar.xz -C /opt/gxtb --strip-components=1 \
 && rm /tmp/gxtb.tar.xz && test -x /opt/gxtb/bin/xtb

# ----------------------------------------------------------------------- xtb
FROM ${UBUNTU_IMAGE} AS xtb
ARG XTB_URL=https://github.com/grimme-lab/xtb/releases/download/v6.7.1/xtb-6.7.1-linux-x86_64.tar.xz
ARG XTB_SHA256=62a8d18778286e815292ee53d76ce447daf460a4dea3782c0f25cbac7019b5df
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates xz-utils \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/xtb.tar.xz "$XTB_URL" \
 && echo "$XTB_SHA256  /tmp/xtb.tar.xz" | sha256sum -c - \
 && mkdir /opt/xtb && tar -xJf /tmp/xtb.tar.xz -C /opt/xtb --strip-components=1 \
 && rm /tmp/xtb.tar.xz && test -x /opt/xtb/bin/xtb

# -------------------------------------------------------------------- pybase
FROM ${UBUNTU_IMAGE} AS pybase
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git build-essential \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
# 3.12 for mepd; 3.11 for AiZynthFinder's own env (it needs Python < 3.13).
RUN uv python install 3.12 3.11

# ---------------------------------------------------------------------- axtb
FROM pybase AS axtb
ARG AXTB_COMMIT
ARG AXTB_WHEEL
ARG AXTB_REPO=https://github.com/atomsforhumanity/axtb.git
ARG RUST_VERSION=1.99.1
ARG MATURIN_VERSION=1.16.0
# Rust compile jobs (empty: one per CPU); e.g. 6 on a shared machine.
ARG CARGO_BUILD_JOBS=
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*
# Only a wheel leaves this stage (the Rust toolchain and sources stay here, for linus).
# The build directory is a cache mount: a new axtb commit recompiles only what changed.
RUN --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cache/cargo-target/axtb \
    set -e; mkdir -p /wheels; \
    case "$AXTB_WHEEL" in lock|source) ;; *) echo "AXTB_WHEEL must be lock or source, not '$AXTB_WHEEL'" >&2; exit 1;; esac; \
    if [ -z "$CARGO_BUILD_JOBS" ]; then unset CARGO_BUILD_JOBS; fi; \
    if [ -z "$AXTB_COMMIT" ]; then echo "AXTB_COMMIT is empty: no axtb source (the image keeps uv.lock's axtb)" >&2; exit 0; fi; \
    git clone -q "$AXTB_REPO" /src/axtb; \
    git -C /src/axtb checkout -q "$AXTB_COMMIT"; \
    curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain "$RUST_VERSION"; \
    if [ "$AXTB_WHEEL" != source ]; then echo "AXTB_WHEEL=$AXTB_WHEEL: the image keeps uv.lock's axtb" >&2; exit 0; fi; \
    CARGO_TARGET_DIR=/root/.cache/cargo-target/axtb PATH="/root/.cargo/bin:$PATH" \
      uv tool run --from "maturin==$MATURIN_VERSION" maturin build --release \
      --auditwheel skip -m /src/axtb/crates/axtb-py/Cargo.toml -i "$(uv python find 3.12)" -o /wheels; \
    git -C /src/axtb rev-parse HEAD > /wheels/COMMIT; \
    ls /wheels/axtb-*.whl
# (--auditwheel skip: axtb declares manylinux_2_28 wheels, which this newer glibc
# can't satisfy; the wheel only ever runs in this image, on the same glibc.)

# --------------------------------------------------------------------- linus
# On the axtb stage: its Rust toolchain, and its source tree, so linus's DFT-D4
# (axtb-d4) is axtb's at the same commit as the image's axtb. LINUS_DIST=1: no
# source-tree path is compiled in, so linus's internal (ORCA-measured) grid
# presets are never found; the web's profile uses linus's own grid (linus:2).
FROM axtb AS linus
ARG LINUS_COMMIT
ARG LINUS_REPO=ssh://git@ssh.github.com:443/atomsforhumanity/linus-develop.git
ARG MATURIN_VERSION=1.16.0
ARG CARGO_BUILD_JOBS=
# GitHub's published SSH host key (github.com and ssh.github.com:443 share it).
ARG GITHUB_HOST_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client patch cmake curl \
 && rm -rf /var/lib/apt/lists/*
# Until linus builds against axtb main itself (atomsforhumanity/linus-develop#1): the two
# D4 calls on axtb main's API. Applied only to a linus that still has the old ones.
COPY deploy/docker/linus-d4-axtb-main.patch /tmp/linus-d4-axtb-main.patch
RUN --mount=type=secret,id=linus_deploy_key \
    --mount=type=secret,id=linus_token \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cache/cargo-target/linus \
    set -e; mkdir -p /wheels; rm -f /wheels/*; \
    if [ -z "$CARGO_BUILD_JOBS" ]; then unset CARGO_BUILD_JOBS; fi; \
    if [ -z "$LINUS_COMMIT" ] || [ ! -d /src/axtb ] \
       || { [ ! -s /run/secrets/linus_deploy_key ] && [ ! -s /run/secrets/linus_token ]; }; then \
      echo "no LINUS_COMMIT, linus secret or axtb: building without linus" >&2; exit 0; fi; \
    if [ -s /run/secrets/linus_deploy_key ]; then \
      echo "github.com $GITHUB_HOST_KEY" > /tmp/known_hosts; \
      GIT_SSH_COMMAND="ssh -i /run/secrets/linus_deploy_key -o IdentitiesOnly=yes -o HostKeyAlias=github.com -o UserKnownHostsFile=/tmp/known_hosts -o StrictHostKeyChecking=yes" \
        git clone -q "$LINUS_REPO" /src/linus; \
    else \
      git -c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$(cat /run/secrets/linus_token)" | base64 -w0)" \
        clone -q https://github.com/atomsforhumanity/linus-develop.git /src/linus; \
    fi; \
    git -C /src/linus checkout -q "$LINUS_COMMIT"; \
    if grep -q with_parallel /src/linus/crates/linus-disp/src/d4.rs; then \
      patch -d /src/linus -p1 < /tmp/linus-d4-axtb-main.patch; fi; \
    mkdir -p /src/linus/.cargo; \
    printf "[patch.'https://github.com/atomsforhumanity/axtb.git']\naxtb-d4 = { path = '/src/axtb/crates/d4' }\n" \
      > /src/linus/.cargo/config.toml; \
    cd /src/linus/crates/linus-py; \
    LINUS_DIST=1 CARGO_TARGET_DIR=/root/.cache/cargo-target/linus PATH="/root/.cargo/bin:$PATH" uv tool run --from "maturin==$MATURIN_VERSION" maturin build \
      --release --strip --auditwheel skip -i "$(uv python find 3.12)" -o /wheels; \
    git -C /src/linus rev-parse HEAD > /wheels/COMMIT; \
    ls /wheels/afh_linus-*.whl

# --------------------------------------------------------------------- retro
FROM pybase AS retro
ENV MEPD_RETRO_DATA=/opt/mepd/retro
# The files pinned (SHA-256) in retro-data.txt: from our mirror, else from
# Zenodo/figshare, and only ever if the checksum matches. DATA_MIRROR="" skips
# the mirror. A file used twice (mepd's and AiZynthFinder's copy) is hard-linked.
ARG DATA_MIRROR=https://public.afh.org/mepd/retro
COPY deploy/docker/retro-data.txt deploy/docker/fetch_data.py /tmp/build/
RUN "$(uv python find 3.12)" -I /tmp/build/fetch_data.py /tmp/build/retro-data.txt "$MEPD_RETRO_DATA" \
      --mirror "$DATA_MIRROR"
# Every file mepd's template method asks for must be among them.
COPY mepd/retro/data.py mepd/retro/aizynth.py mepd/retro/stock.py deploy/docker/aizynth-constraints.txt /tmp/build/
RUN "$(uv python find 3.12)" -c "import importlib.util as u, sys; \
s = u.spec_from_file_location('retro_data', sys.argv[1]); m = u.module_from_spec(s); \
sys.modules[s.name] = m; s.loader.exec_module(m); \
missing = [n for n in m.FILES if m.path(n, download=False) is None]; \
sys.exit(f'add to deploy/docker/retro-data.txt: {missing}' if missing else 0)" /tmp/build/data.py
# AiZynthFinder in its own env, set up as `mepd retro setup --aizynthfinder`
# does (mepd/retro/aizynth.py) but pinned throughout (aizynth-constraints.txt;
# it conflicts, on purpose, with any other aizynthfinder VERSION), with its config.yml written from its own
# download_public_data's file list and template (so a version that renames a
# file fails here, not at run time), and the ZINC stock as InChIKeys for mepd.
RUN set -eu; \
    ver="$(sed -n 's/^VERSION = "\(.*\)"/\1/p' /tmp/build/aizynth.py)"; \
    keys="$(sed -n 's/^ZINC_KEYS = "\(.*\)"/\1/p' /tmp/build/stock.py)"; \
    env="$MEPD_RETRO_DATA/aizynth-env"; data="$MEPD_RETRO_DATA/aizynth-data"; \
    uv venv --no-config --python 3.11 "$env"; \
    uv pip install --no-config --no-cache --python "$env/bin/python" -c /tmp/build/aizynth-constraints.txt \
      "aizynthfinder==$ver" "numpy<2"; \
    "$env/bin/python" -c "import os, sys; \
from aizynthfinder.tools.download_public_data import FILES_TO_DOWNLOAD as F, YAML_TEMPLATE as T; \
p = lambda k: os.path.join(sys.argv[1], F[k]['filename']); \
missing = [p(k) for k in F if not os.path.exists(p(k))]; \
sys.exit(f'add to deploy/docker/retro-data.txt: {missing}') if missing else None; \
open(os.path.join(sys.argv[1], 'config.yml'), 'w').write(T.format(*map(p, ['policy_model_onnx', \
'template_file', 'ringbreaker_model_onnx', 'ringbreaker_templates', 'filter_policy_onnx', 'stock'])))" "$data"; \
    "$env/bin/python" -c "import pandas as pd, sys; df = pd.read_hdf(sys.argv[1], 'table'); \
open(sys.argv[2], 'w').write('\n'.join(df['inchi_key'].astype(str)) + '\n')" \
        "$data/zinc_stock.hdf5" "$MEPD_RETRO_DATA/$keys"

# ---------------------------------------------------------------------- deps
FROM pybase AS deps
ENV UV_PROJECT_ENVIRONMENT=/opt/mepd/venv
WORKDIR /src
# uv.lock pins every package. --locked: a pyproject.toml change without an
# updated lock (`uv lock`) fails here, rather than building untested versions.
COPY pyproject.toml .python-version uv.lock ./
# Wheels uv.lock takes from the repository (tool.uv.sources), not from an index.
COPY deploy/wheels ./deploy/wheels
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# -------------------------------------------------------------------- dftenv
# A second venv, /opt/dft/venv: linus (in-process DFT) driven by qcopt (transition states,
# IRCs, minimizations) through qccompute, on the final qc* releases, from deploy/dft-env/uv.lock.
# mepd's venv above keeps the qc* versions of before the port (qcdata 0.23), with which no
# released linus runs; this one is for DFT steps on structures mepd made (the channels paper's
# re-optimizations and IRCs) until mepd takes the new stack. In this image, so on one glibc:
# linus gives the same bits on every CPU it runs on (linus docs/usage.md, Reproducibility).
FROM pybase AS dftenv
ENV UV_PROJECT_ENVIRONMENT=/opt/dft/venv
WORKDIR /src/dft-env
COPY deploy/dft-env/pyproject.toml deploy/dft-env/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --python 3.12

# -------------------------------------------------------------------- models
FROM deps AS models
ENV HOME=/home/mepd
COPY deploy/docker/prefetch.py /tmp/build/prefetch.py
# Model weights into $HOME's caches: AIMNet2, ANI-2x (ReactionT5 and UMA: own stages).
ARG PREFETCH_MODELS=1
RUN if [ "$PREFETCH_MODELS" = 1 ]; then /opt/mepd/venv/bin/python /tmp/build/prefetch.py models; fi \
 && mkdir -p "$HOME/.cache"

# ----------------------------------------------------------------------- uma
# FAIR-Chem UMA weights (gated; see FAIRCHEM_MODELS at the top), in a stage
# and a layer of their own. On pybase, with only huggingface_hub (pinned here,
# not from uv.lock): a dependency change neither downloads nor pushes them
# again. A secret is not part of BuildKit's cache key, so the step's key is the
# model list: a build that names models and has no token fails here, rather
# than reusing a step that ran without one.
FROM pybase AS uma
ENV HOME=/home/mepd
COPY deploy/docker/fetch_uma.py /tmp/build/fetch_uma.py
ARG FAIRCHEM_MODELS
RUN --mount=type=secret,id=hf_token,required=false --mount=type=cache,target=/root/.cache/uv \
    mkdir -p "$HOME/.cache/fairchem"; \
    if [ -z "$FAIRCHEM_MODELS" ]; then \
      echo "FAIRCHEM_MODELS is empty: no FAIR-Chem models in this image"; \
    elif [ ! -s /run/secrets/hf_token ]; then \
      echo "FAIRCHEM_MODELS=\"$FAIRCHEM_MODELS\" needs a Hugging Face token: build with" \
           "--secret id=hf_token,env=HF_TOKEN, or --build-arg FAIRCHEM_MODELS= to leave them out" >&2; \
      exit 1; \
    else \
      HF_TOKEN="$(cat /run/secrets/hf_token)" UV_CACHE_DIR=/root/.cache/uv \
        uv run --no-project --no-config --python 3.12 --with huggingface_hub==1.33.0 \
        python /tmp/build/fetch_uma.py $FAIRCHEM_MODELS; \
    fi

# ---------------------------------------------------------------- reactiont5
# ReactionT5's models (public, ~1.6 GB), for `mepd retro --method reactiont5`.
# Like `uma`: on pybase with only huggingface_hub, so uv.lock changes don't
# download or push them again.
FROM pybase AS reactiont5
ENV HOME=/home/mepd
COPY deploy/docker/fetch_reactiont5.py /tmp/build/fetch_reactiont5.py
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv uv run --no-project --no-config --python 3.12 --with huggingface_hub==1.33.0 \
      python /tmp/build/fetch_reactiont5.py \
 && rm -rf "$HOME/.cache/huggingface/xet"      # download logs and staging, not weights

# --------------------------------------------------------------------- stock
# The lookup indexes mepd builds the first time a retrosynthesis uses a stock
# (mepd/retro/stock.py): ZINC's 10.5 M InChIKeys as a sorted uint64 array
# (80 MB) and the PaRoutes stocks' InChIKeys. Built here, they are not rebuilt
# after every container restart. Needs only mepd/retro (mepd's __init__ is lazy).
FROM deps AS stock
ENV MEPD_RETRO_DATA=/opt/mepd/retro
COPY --from=retro /opt/mepd/retro /opt/mepd/retro
COPY mepd/__init__.py /tmp/stock/mepd/__init__.py
COPY mepd/retro /tmp/stock/mepd/retro
RUN PYTHONPATH=/tmp/stock /opt/mepd/venv/bin/python -c "from mepd.retro.stock import load; \
print(load(['zinc', 'paroutes-n1', 'paroutes-n5']).describe())"

# ------------------------------------------------------------------- runtime
FROM ${UBUNTU_IMAGE} AS runtime
# (FAIRCHEM_MODELS, AXTB_COMMIT and LINUS_COMMIT are declared further down, just
# before the ENV that records them: a stage's build args are part of the cache key
# of every RUN after them, so declared here a new axtb or linus commit rebuilt
# every layer of the image, all ~18 GB exported and pushed again.)
# Links the image to its repository on GHCR (and its access to the repo's).
LABEL org.opencontainers.image.source=https://github.com/atomsforhumanity/mepd \
      org.opencontainers.image.description="mepd web app with its chemistry programs, models and data" \
      org.opencontainers.image.licenses=MIT
# libgomp/libgfortran: g-xTB and GSM. The X libraries: the Cairo bundled in
# openbabel-wheel (its plugins fail to load without them). gcc + libc headers:
# Triton (UMA on the GPU) compiles a small C helper on first use. tini: PID 1
# that forwards signals and reaps the job processes mepd starts.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libgomp1 libgfortran5 libstdc++6 \
      libxrender1 libxext6 libx11-6 libexpat1 gcc libc6-dev tini \
 && rm -rf /var/lib/apt/lists/* \
 && userdel -r ubuntu 2>/dev/null || true \
 && useradd --uid 1000 --create-home --home-dir /home/mepd --shell /bin/bash mepd \
 && mkdir -p /data && chown mepd:mepd /data

# Layers from the most to the least stable, so a code change ships as one
# small layer on top and every layer below it is reused (in the cache, the
# registry and on the nodes that already pulled an earlier image).
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=pybase /opt/python /opt/python
COPY --from=conda /opt/tools /opt/tools
COPY --from=conda /opt/psi4 /opt/psi4
COPY --from=gsm /opt/gsm /opt/gsm
COPY --from=gxtb /opt/gxtb /opt/gxtb
COPY --from=xtb /opt/xtb /opt/xtb
COPY --from=retro --chown=mepd:mepd /opt/mepd/retro /opt/mepd/retro
# Only the indexes from `stock` (newer than their sources, so mepd uses them).
COPY --from=stock --chown=mepd:mepd /opt/mepd/retro/zinc_stock_inchikeys.u64.npy \
     /opt/mepd/retro/stock_n1.inchikeys /opt/mepd/retro/stock_n5.inchikeys /opt/mepd/retro/
COPY --from=models --chown=mepd:mepd /home/mepd /home/mepd
# fairchem keeps its weights in a cache of its own, not Hugging Face's.
COPY --from=uma --chown=mepd:mepd /home/mepd/.cache/fairchem /home/mepd/.cache/fairchem
COPY --from=reactiont5 --chown=mepd:mepd /home/mepd/.cache/huggingface /home/mepd/.cache/huggingface
COPY --from=deps /opt/mepd/venv /opt/mepd/venv
COPY --from=dftenv /opt/dft/venv /opt/dft/venv
# A source-built axtb over the locked one, with AXTB_WHEEL=source (numpy, its one
# dependency, is there); otherwise the venv keeps uv.lock's axtb.
RUN --mount=type=bind,from=axtb,source=/wheels,target=/tmp/axtb \
    if ls /tmp/axtb/*.whl >/dev/null 2>&1; then \
      uv pip install --no-deps --no-cache --python /opt/mepd/venv/bin/python /tmp/axtb/*.whl; fi
# linus likewise (numpy, qcdata, qccodec and pydantic, its dependencies, are there).
RUN --mount=type=bind,from=linus,source=/wheels,target=/tmp/linus \
    if ls /tmp/linus/*.whl >/dev/null 2>&1; then \
      uv pip install --no-deps --no-cache --python /opt/mepd/venv/bin/python /tmp/linus/*.whl; fi
RUN ln -s /opt/tools/bin/crest /opt/tools/bin/xtb /opt/tools/bin/packmol /usr/local/bin/
COPY --chmod=755 deploy/docker/entrypoint.sh /usr/local/bin/mepd-entrypoint

ARG FAIRCHEM_MODELS
ARG AXTB_COMMIT
ARG AXTB_WHEEL
ARG LINUS_COMMIT
ENV PATH=/opt/mepd/venv/bin:/usr/local/bin:/usr/bin:/bin \
    HOME=/home/mepd \
    GXTB_EXECUTABLE=/opt/gxtb/bin/xtb \
    XTB_EXECUTABLE=/opt/xtb/bin/xtb \
    GSM_EXECUTABLE=/opt/gsm/bin/gsm \
    MEPD_PSI4_PYTHON=/opt/psi4/bin/python \
    MEPD_RETRO_DATA=/opt/mepd/retro \
    MEPD_NO_DOWNLOAD=1 \
    MEPD_WEB_STATE_DIR=/data/state \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    OMP_STACKSIZE=1G \
    # The same bits on every CPU: numpy/scipy's OpenBLAS (DYNAMIC_ARCH) on its Sandybridge kernels and
    # numpy's own SIMD loops at AVX2, whatever the node offers. Unpinned, 11 of 25 numpy/scipy
    # primitives differed between an AMD Zen 5 (AFH) and an Intel node. Not Haswell: on Zen 5 its (and
    # the Zen) kernels segfault in np.linalg.lstsq on an ill-conditioned 1200 x 62 system that
    # Sandybridge, SkylakeX and the default handle. Long BLAS products (inner dimension >= ~1000) still
    # differ across CPUs under any core type: code whose bits must match avoids them.
    OPENBLAS_CORETYPE=Sandybridge \
    NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR \
    # MKL (molecularGSM links it, /opt/gsm) on its CPU-independent code path: GSM's final string differed
    # between the two CPUs with MKL_CBWR=AVX2 and agreed bit for bit with COMPATIBLE.
    MKL_CBWR=COMPATIBLE \
    TORCHDYNAMO_DISABLE=1 \
    PYTHONUNBUFFERED=1 \
    MEPD_FAIRCHEM_MODELS=${FAIRCHEM_MODELS} \
    MEPD_AXTB_COMMIT=${AXTB_COMMIT} \
    MEPD_AXTB_WHEEL=${AXTB_WHEEL} \
    MEPD_DFT_PYTHON=/opt/dft/venv/bin/python \
    MEPD_LINUS_COMMIT=${LINUS_COMMIT} \
    MEPD_MODE=demo MEPD_PORT=8765 MEPD_MAX_JOBS=4

# mepd itself, into the venv above (its dependencies are all there already):
# a layer of a few MB, the only one most commits change.
RUN --mount=type=bind,target=/tmp/src,rw \
    uv pip install --no-deps --no-cache --compile-bytecode --python /opt/mepd/venv/bin/python /tmp/src

USER mepd
# Checked at build time, as the user it runs as: every program and data set
# is there and runs (and the caches the check fills stay writable by mepd).
RUN mepd-entrypoint check
WORKDIR /data
VOLUME /data
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"MEPD_PORT\"]}/login', timeout=4)"
ENTRYPOINT ["/usr/bin/tini", "--", "mepd-entrypoint"]
CMD ["serve"]
