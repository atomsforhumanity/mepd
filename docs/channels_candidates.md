# How `mepd channels` generates path-search candidates

`mepd channels` turns one reactant/product pair into a set of path searches
(MSMEP), then optimizes and classifies every TS those searches find. This
page describes exactly how that set is built, with the defaults, and states
the assumption each step rests on, so it's clear where the method should and
shouldn't be trusted.

Default command:

```
mepd channels --start <R> --end <P> -i inputs.toml --workers N
```

`--start`/`--end` take xyz files or SMILES. Both can instead be given as one
reaction SMILES, `--reaction "C=CCOC=C>>C=CCCC=O"` (agents in
`reactants>agents>products` are ignored). Its atom map numbers are used when
every heavy atom has one; otherwise SLAPMapper maps it, and hydrogens (and
ties between mappings) go to the smallest endpoint RMSD. `--atom-mapping`
still weighs the alternatives, as for any other input.

**Identity reactions.** A pair whose start and end are the same species with
other atoms bonded (Cl⁻ + CH₃Cl → ClCH₃ + Cl⁻, a degenerate rearrangement) is
a reaction, and its transition states are reported in `channels/`. Which
atoms change must be given, because no mapper can know it (the cheapest
mapping of such a pair maps the reactant onto itself): either a `--reaction`
whose atoms all carry map numbers, e.g.
`--reaction "[Cl-:1].[CH3:2][Cl:3]>>[Cl:1][CH3:2].[Cl-:3]" --charge -1`, or
`--start`/`--end` files in one atom order with `--no-atom-mapping`. For files
with atom mapping on, the numbering is weighed against the mapper's as for
any other pair: two files of one molecule in different atom orders are
renumbered and end as identical endpoints with nothing to search, and the
run then names the two forms above.

The defaults are: `--atom-mapping` on, `--backend rdkit`, `--n-conformers 50`
(at most 50 conformers per endpoint; 0 = no cap), `--n-embed 0` (automatic),
`--max-pairs 0` (no cap), `--pairs-per-mechanism 3`, `--rmsd-cutoff 0.1` bohr.
(The web form starts from `n_conformers` 0, no cap.) Every run writes
`stats.json` (how many candidates survive each stage, and the time spent in
each) and `pair_mechanisms.json` (what each path search is).

## 1. Endpoints

A SMILES endpoint is embedded (RDKit, with openbabel as a fallback for
multi-fragment sides) and minimized with the engine (`--minimize-ends`). The
product's atom order is then set from SLAPMapper by a single geodesic-scored
choice (`_check_endpoint_atom_mapping`). **That choice only fixes a
consistent atom ordering to start from; it doesn't restrict the
mechanisms** (step 6 re-maps every pair).

## 2. Conformer generation (per endpoint)

The input geometry is always the first conformer.

**RDKit** (`--backend rdkit`)
- ETKDGv3 embeddings. The number is set from the rotatable-bond count
  (Ebejer et al. 2012): 50 for up to 7, 200 for 8–12, 300 above.
- **Two batches of that size, pooled** (`--rdkit-torsion-prefs both`): one
  with ETKDG's experimental torsion preferences and one without (plain
  distance geometry). The preferences are crystal-structure statistics and
  all but forbid conformers that are rare in crystals but matter for
  reactions. Butadiene comes out s-trans in 300 of 300 embeddings with them,
  so a Diels–Alder never got an s-cis diene. Without them, the same 300
  include 58 s-cis. The rougher geometries are cleaned up by MMFF and the
  engine minimization.
- RDKit's seed is `--random-seed + 1`. With a seed of exactly 0, RDKit gives
  every conformer the same geometry.
- Each embedding is relaxed with MMFF94. An optional MMFF energy window is
  available (`--rdkit-ewin`, off by default).
- **Multi-fragment sides (complexes): each fragment's sampled conformation
  is Kabsch-aligned back onto that fragment's position in the input.**
  ETKDG otherwise stacks the fragments on top of each other.
- *Limitations:*
  - RDKit samples each fragment's internal conformation only, **never how the
    fragments are arranged relative to each other.** The input arrangement is
    the only one tried.
  - Where MMFF has no parameters (radicals, unusual valences), embeddings stay
    unrelaxed.

**CREST** (`--backend crest`)
- iterative metadynamics at GFN2-xTB (`--crest-method`), with a
  6 kcal/mol window (`--crest-ewin`);
- single-threaded: `-T` and `OMP_NUM_THREADS` are pinned together, since
  CREST scales poorly;
- CREST's own topology check drops frames whose bonding changed, and frames
  with a different atom order are dropped;
- CREST also samples the arrangement of fragments in a complex.
- **For an endpoint made of more than one molecule, CREST runs in NCI mode**
  (`--nci`, an ellipsoidal wall around the complex; `--no-crest-nci` turns
  it off). Without it, a loosely bound complex comes apart during the
  metadynamics. Butadiene + ethylene gave 764 "conformers", 744 of them the
  two molecules drifted 5–72 Å apart at the same energy, and so 1,610 pairs.
  With it: 60 frames, all in contact.
- *Limitations:*
  - It costs minutes per endpoint, against well under a second for RDKit.
  - It isn't deterministic, so pools change from run to run.
  - It samples at GFN2-xTB, not at the engine's level; step 3 re-minimizes
    everything.

## 3. Deduplication, twice

1. **snap-RMSD** (`qcinf.snap_rmsd`): permutation-aware and rotationally
   aligned. A conformer is kept only if it is at least `--rmsd-cutoff`
   (0.1 bohr) from every conformer already kept, walking from lowest
   energy up (the backend's energy: MMFF or CREST's; the input geometry
   first). A candidate that doesn't perceive as the same molecule is
   rejected, and the count goes to `n_rejected_not_isomorphic` in
   `stats.json`. If more than `--n-conformers` (50) are left, that many
   are picked by farthest-point selection (each new pick the one furthest
   from those already picked), before the engine minimization.
2. **Engine minimization, then snap-RMSD again**, because distinct
   starting geometries often relax into the same minimum. This second pass
   walks the pool in the order of step 1 (it is not sorted again by the
   engine's energies): of two conformers that relaxed into one minimum, the
   one earlier in the pool is kept. The result depends on that order: with
   three conformers in a row, each within the cutoff of the next, either
   two or one survive. A conformer whose
   bonds no longer match the kept ones after minimization is dropped as
   another molecule, logged as that and counted in
   `n_minimized_other_molecule`.

3. **Complexes only, compared molecule by molecule** (`--complex-energy-tol`,
   default 0.5 kcal/mol; 0 turns it off). Two conformers of a multi-molecule
   endpoint count as the same when every molecule's own conformation matches
   (snap-RMSD per fragment) and the engine energies agree within the
   tolerance. The lowest-energy one is kept. All-atom snap-RMSD can't do
   this: moving one molecule 0.5 bohr further away already makes a "new"
   conformer, though neither molecule changed and the energy barely did.
   Arrangements that differ in energy by more than the tolerance are kept,
   because the reactive approach geometry is usually one of those. With both
   this and NCI mode, butadiene + ethylene gives 8 reactant conformers (16
   pairs), all in contact, including 3 with s-cis butadiene.

*Limitations:*
- snap-RMSD counts hydrogens and only removes near-exact duplicates.
  Conformers that differ only in how an end group is rotated survive as
  distinct.
- The complex rule deliberately collapses arrangements that are
  energy-degenerate. If two arrangements with the same energy lead to
  different chemistry, only one of them is searched.

## 4. Mirror images: merged in one pool, or added to one

For an achiral molecule, mirror-image conformers (gauche+/gauche−) have
equal energies and give mirror-image paths, but snap-RMSD (rotation only)
doesn't see them as the same.

They are merged in **exactly one** of the two pools: whichever leaves fewer
pairs. With reactant conformers {R, R\*} and product conformers {P, P\*},
(R, P) mirrors (R\*, P\*), and (R, P\*) mirrors (R\*, P). Those are two
genuinely different combinations, and merging in both pools would keep only
one of them.

For a molecule with stereocentres, a conformer can't match another's mirror
image unless it is the enantiomer, so this step can't merge a genuine
conformer away.

**When exactly one end is achiral** (isoprene + methyl acrylate → a chiral
adduct), nothing is merged in that end's pool. Instead the mirror image of
every one of its conformers that has no mirror twin in the pool is **added**
(`n_mirror_images_added` in `stats.json`). (R\*, P) is the mirror of (R, P\*),
a pair with the other enantiomer of the product, which no pool holds; without
R\* one approach (the other face of the reactant) would never be searched.
Step 7 then selects pairs in two halves: those with an added mirror image
and those without.

*Limitation:* a pool that keeps a conformer that is its own mirror image
(anti butane) still gives mirror-image pairs with the other pool's
gauche+/gauche−: (anti, gauche+) and (anti, gauche−) both stay.

Not applied to QM/MM runs (the environment is not achiral), nor with
`--pair-from` other than `both`.

## 5. Pairing

Every reactant conformer is paired with every product conformer
(`--max-pairs 0`). Pairs aren't searched yet; step 7 decides which are.

## 6. Mechanisms per pair (SLAPMapper)

For each conformer pair (`select_per_mechanism`, parallel over `--workers`):

1. **SLAPMapper with `binary=True`** gives the correspondences tied at the
   minimum cost. Bonds are perceived from the geometry by openbabel, and **bond
   orders are ignored.**
2. The results are grouped into **mechanisms** (`mechanism_key`): the bonds
   broken and formed, with each atom named by its element and its graph
   symmetry class. Relabeled copies, and the same mechanism in another pair,
   therefore get the same key.
3. Each mechanism is **fully expanded** into every relabeling of its
   symmetry-equivalent atoms: its relabelings by the reactant's symmetries
   (`expand_mapping_fully`; snap's picks first), capped at 200 per mechanism
   (a fixed limit, `mepd.inputs.MAPPING_CANDIDATE_LIMIT`, not an option;
   `--atom-mapping-candidates`, default 3, is something else: the most path
   searches of a `--pair-from` run).
4. Every variant is scored against **this pair's geometry** with
   `--atom-mapping-metric` (default: snap + GI + xtb, below). The best variant
   **within each mechanism** is kept. A bad hydrogen assignment can force a
   CH₂ to rotate along the path, so this is decided per pair. **Scores never
   choose between mechanisms.**
5. The pair's current ordering is scored as a variant of whichever mechanism
   it implies. If it isn't one of SLAPMapper's mechanisms, it becomes a
   mechanism of its own, with its own symmetry variants scored the same way,
   but only those that leave every heavy atom where the ordering put it
   (which of a methyl's hydrogens goes where): an atom-mapped reaction SMILES
   numbers the heavy atoms, and its hydrogens are numbered by the embedding.
   For an identity reaction (both ends one species, the ordering changes
   bonds) SLAPMapper's own mapping, the reactant onto itself, is left out.

*Assumptions and limits:*
- Only **minimal-cost mappings under adjacency** are proposed.
  - A mechanism that needs more bond edits than the minimum is **never
    tried**, e.g. an extra proton shuttle, or a route that only wins once
    bond orders count.
  - The [3,3] Claisen is found only because ignoring bond orders makes it tie
    with the [1,3] shift.
- The cap of 200 variants truncates the cross product for systems with many
  equivalent groups (three methyls already give 6³ = 216).
- **Cost: scoring every variant of every mechanism for every pair can
  dominate a run.** Reaction-QM `RXN_0000104508` (19 atoms, 9 × 21 conformers)
  spent **3,709 s mapping 189 pairs** (3 workers) to launch 3 path searches,
  about 60 s per pair, because its hydrogen groups multiply to the 200-variant
  cap and each variant is a full geodesic interpolation. This is an open
  problem, and that reaction is a test case for it.
  - *Rejected:* pre-ranking variants by aligned endpoint RMSD and
    interpolating only the best few. It was about 30× faster, but it discards
    variants before they are scored, and so can discard the labeling that
    leads to the right path. A replacement has to keep every variant in play,
    or prove the ones it drops can't win.
- Mechanisms are told apart by openbabel's bonds between the two endpoint
  minima. Mechanisms that break and form the same bonds but differ in
  stereochemistry (e.g. conrotatory versus disrotatory) get the **same key**.

### Beyond the minimum: `--explore-mechanisms N`

SLAPMapper's minimal mappings never touch a molecule that is the same on both
sides (a catalyst, a solvent molecule): the fewest bond edits leave it out.
`--explore-mechanisms N` adds up to N mechanisms with more bond edits
(`atom_mapping.explore_mechanisms`): starting from SLAPMapper's mappings, the
images of two same-element atoms (or of two groups) are swapped, and a swap is
kept when it adds at most two bond edits, five swaps deep. There is no rule
about which atoms may move. One mapping per new route is kept, ranked by

1. the number of bonds broken plus formed, fewest first;
2. at equal count, the number of those bonds that join an H to a carbon,
   fewest first: a proton passed between heteroatoms (a catalyst's O–H or
   N–H) comes before an H handed on through a C–H.

Their keys start with `explored:`; a molecule that takes part and is found
again at the end adds `[catalytic: <formula>]`.

- **Cost.** Measured on three 31–34-atom steps beside L-proline (512–1800
  pairs, N = 20): 0.4–0.6 CPU-seconds per pair for all 21 mechanisms (snap's
  placements, one per mechanism, are most of it): 18–52 s on 32 threads,
  43–116 s on 8 cores.
- **The search runs once per reaction.** It reads the two bond graphs and
  SLAPMapper's mappings only, so every conformer pair gets the same answer;
  it is computed once per process. On acetone → enol beside acetaldehyde and
  L-proline (34 atoms, 512 pairs) it was 1.2 s of each pair's 1.8 s.
- **With `--explore-molecule` only** (an added molecule's scan, `mepd addmol test`), the two prunings below,
  the queue order of steps 8-9, the shared lanes and `searches.json` apply; without it (`mepd discovery
  expand`, a plain `mepd channels`) mechanisms are listed and queued as before them (by name).
- **SLAPMapper's own mechanism is not listed again.** A mapping that is one
  of SLAPMapper's with the reactant's atoms renamed by a symmetry of its bond
  graph (the other methyl of an acetone) is the same mechanism and is left
  out; the symmetry variants of step 3 and snap's picks cover it.
- **A mechanism is listed once.** A mapping that is one of SLAPMapper's, or
  an earlier explored one, through symmetry-equivalent atoms of the reactant
  or the product (the reactant's bonds and the bonds the mapping gives the
  product, as one two-layer graph, are isomorphic) is left out the same way,
  and its place goes to the next mechanism in the ranking. (Keys ending `[route 2]` remain where two
  mechanisms share a name by symmetry class but are not related by a
  symmetry of the whole reactant.)
- **`--explore-molecule SMILES`** keeps, of the explored mechanisms, the N
  best-ranked in which that molecule of the start takes part: a bond that
  breaks or forms has one of its atoms. SLAPMapper's own mechanisms, in which
  the molecule may be a bystander, are always kept beside them. The molecule
  is found by its bond graph (hydrogens included; no stereochemistry); every
  copy of it in the start counts.
- *What a mapping cannot express:* a covalent route (an enamine, say). Its
  net reaction has the bystander's or a relay's atom correspondence; the
  intermediates are not in one mapping.

## 7. Pair subselection

For each mechanism, only the `--pairs-per-mechanism` pairs (default **3**)
with the best step-6 scores get a path search. Every mechanism is tried,
from the pairs whose geometry suits it best. What the score is depends on
`--atom-mapping-metric`: with the default (snap + GI + xtb, below) pairs are
ranked by the **endpoint RMSD of snap's pick**, not by a geodesic path; the
GI paths and xtb profiles only choose each kept pair's numbering.

- **Twice K when one end got mirror images added** (step 4): per mechanism,
  the K best pairs with an added mirror image and the K best of the others,
  because the mirror half scores worse yet is a different approach.
- **A start from the wrong face goes last.** When a mechanism has more than
  K pairs, a pair whose start holds the partner of a forming bond on the
  other side of an atom that the product makes a stereocentre
  (`_wrong_face`) is ranked after every other pair, whatever its score: its
  path would have to turn the partner over.

*Limitation:* least motion (endpoint RMSD, or geodesic length with the GI
metrics) is rewarded, and the closest
pairs **aren't necessarily the ones leading to the lowest TS**. On the
Claisen, the 3 best [3,3] pairs all found the boat TS (37.7 kcal/mol). The
chair (32.8) was reached, but only by one of the [1,3]-mapped searches. The
value of K has only been checked against the every-pair run on that one
system. Raise K, or use 0 (every pair × every mechanism), when a missed
low channel would matter.

### Snap + GI + xtb (the default, `--atom-mapping-metric snap-gi-xtb`)

A mechanism's symmetry variants are the relabelings of SLAPMapper's
correspondence by the reactant's own symmetries (nauty, atoms colored by
RDKit symmetry class): the ones that keep every reactant bond, so every
variant is the same mechanism. Permuting a symmetry class freely instead
would also swap hydrogens between different methyl carbons, implying bonds
that break and form outside the mechanism.

1. Each pair × mechanism is scored by snap's pick: the reactant is factored
   into a core and its symmetric groups (a methyl's hydrogens, a CF3's
   fluorines; depth 2 also whole substituents and rings), and each group's
   own permutations are scored by endpoint RMSD in turn (qcinf's snap-RMSD,
   with four settings). Milliseconds per pair, whatever the size of the
   symmetry group. Pairs are ranked by that RMSD.
2. For the `--pairs-per-mechanism` pairs kept, snap's few picks (one to
   three, usually one) are each interpolated (GI) and given GFN2-xTB
   single points; the pick whose profile peaks lowest is searched.

Without xtb the shortest interpolation is taken, without a working
interpolation the lowest RMSD among snap's picks, and without snap (no
nauty) the lowest endpoint RMSD over all variants. A single pair
(`mepd run`, TS search) pools snap's picks from every SLAPMapper candidate
and the current numbering and ranks them the same way.

On 16 mechanisms of 12 reactions (playgroud/results/mapping_bench), snap +
GI + xtb gave the interpolation with the lowest highest point in 12, against
7 for GI over every variant (the shortest path is not the least strained),
at 2 s per mechanism against 83 s.

### Filtered GI path (`--atom-mapping-metric rmsd-geodesic`)

Scoring every pair × mechanism by GI path (geodesic interpolation length)
is the expensive part of step 6. On KAIST rxn_186 (64 × 37 conformers,
2368 pairs) it used up a whole 600 s search budget before any path search
started, and 7 of the 72 geodesic runs in the direct-only sweep failed
that way.

The filtered GI path works in two stages:
1. Every pair × mechanism is scored by endpoint RMSD, which costs
   microseconds per pair.
2. Per mechanism, only the pairs within `--atom-mapping-rmsd-window`
   standard deviations of the lowest RMSD (default **1**; profile
   `atom_mapping_inputs.rmsd_window`) get GI paths, at least
   `--pairs-per-mechanism` of them. Their GI paths choose each pair's
   symmetry variant and rank the pairs.

A pair's own symmetry variants are always compared by GI path. On 149
KAIST pairs, endpoint RMSD agreed with the GI path's choice of variant only
34 times, and preferred the GI path's *worst* variant 18 times.

What the window keeps, on the direct-only KAIST sweep (60 mechanisms, 8084
pairs, 180 GI-path picks; a "pick" is among the GI path's top 3 per
mechanism over every pair):

| Window | GI-path picks kept | Pairs GI-scored |
|---|---|---|
| lowest + 1σ | 56% (7 mechanisms lose all) | 6% |
| lowest + 2σ | 82% | 21% |
| lowest + 3σ | 96% | 51% |

With 1σ, rxn_186's mapping step takes 21 s: 52 of 2368 pairs are
GI-scored. Widen the window (the web form's *RMSD window*, or *Sample more
paths*) when a missed channel would matter.

## 8–9. Path search, TS optimization, classification

- One MSMEP per selected (pair, mechanism), run `--workers` at a time.
- **A rerun into the same folder** continues it, and checks what it reuses:
  - A pair folder (`pairs/pair_<i>_<j>/`) is reused only for the two structures it was searched for.
    `pair_identity.json` in it holds one sha256 of both structures (symbols, charge, multiplicity,
    geometry rounded to 0.001 bohr, in their atom order, which carries the atom mapping). A folder
    from before that file is compared by the ends of its stored root path. A folder that holds
    another pair's search (the pools were sampled differently: another seed, cap or backend) is
    moved to `pairs-replaced/pair_<i>_<j>.<date-time>/` together with its `ts/` files, a warning
    says so, and the pair is searched.
  - A label names one search for good: `pair_mechanisms.json` keeps every label an earlier run
    gave out (`not_in_this_run`; `retired` when that search now runs under another label because
    the pools grew past it).
  - `channels/`, `alternate-channels/` and `offtarget-exit-channels/` are removed and written
    again whenever a run classifies, so nothing an earlier run classified otherwise stays.
  - A TS in `ts/` without its IRC gets it, unless `<label>_irc_failed.txt` says the IRC failed under
    the same numerics (its second line, `irc numerics: ...`, is `mepd.numerics.numerics_epoch("irc")`);
    a note from other numerics, or without that line, is retried once.
- **Order.** With `--explore-molecule`, the searches are queued mechanism by mechanism in the order of
  step 6: SLAPMapper's own mechanisms, then the explored ones as ranked (without it, by mechanism name);
  within a mechanism, its best-scoring pairs first. The order decides what
  is searched first (and what a `--search-budget` leaves out), never whether
  a mechanism is searched.
- **`searches.json`** (with `--explore-molecule`) is rewritten whenever a search or a TS's IRC finishes,
  so a reader can poll it and a stopped run leaves it; a search's tree and a TS's IRC are read once their
  process has finished (never half-written), and a write that fails never stops the run:
  - `start_molecules`: the molecules of the start, each with its atom indices
    and SMILES (from the bond graph, no stereochemistry);
  - `searches`: every path search in queue order with its `pair` folder, the
    `mechanism` it was started for, the `molecules` that mechanism changes
    bonds in (`atoms`, `smiles`, `returned`: found again at the end), and
    its `status` (`queued`, `running`, `searched`; at the end `failed` or
    `not_run`);
  - per search, `transition_states`: each TS with its `status`
    (`ts_pending`, `ts_failed`, `irc_pending`, `irc_failed`, `verified`,
    `not_a_reaction`), its files (`ts`, `irc`, under `ts/`), `barrier_kcal`
    (electronic; above the lowest start conformer while the run goes, and
    above the run's barrier zero of section 10, `barrier_zero_hartree`,
    once it has classified: entries written earlier are corrected then), `joins_start_and_end`,
    `irc_ends` (SMILES), `irc_end_checks` (`first` and `last` of the IRC file: `status` and
    `lowest_frequency_cm1`, see *IRC ends* below), `bonds_broken` and `bonds_formed` between the IRC
    ends (atom indices), the `molecules` those bonds touch with `returned`,
    `mechanism_found` (the step-6 key of the IRC ends) and
    `is_searched_mechanism`; once the run has classified, `channel` (its
    folder, e.g. `channels/channel_0`).

  A TS with `joins_start_and_end` true and a returned molecule among its
  `molecules` is a verified channel through that molecule. (With
  `--workers 1` the TS optimizations and IRCs run after the last search, so
  the transition states appear then.)
- **Processes.** `--workers` is the number of lanes. Searches and the TS/IRC
  follow-ups of finished searches share them: a follow-up takes a freed lane
  before the next queued search, so a TS is verified as soon as it is found
  and no more than `--workers` processes work while searches are queued or
  running. Once none are, what is left runs on as many processes as the
  searches had in all (workers × parallel-workers × the engine's own width).
  `--parallel-workers` and the engine's width, when left to auto, are sized
  from the CPUs the run may use (its affinity mask and its container's limit,
  `mepd.cpus.available_cpus`), not from `--workers`: `--workers 8
  --parallel-workers 1` on a 24-CPU machine gives each search 3 engine
  threads and the last pass 24 processes. To hold a run to k cores on a
  shared machine, start it under `taskset -c` (or in a container limited to
  k CPUs).
- A pair whose root NEB fails is skipped instead of stopping the run.
- **IRC ends.** Each end of an IRC is minimized and its frequencies are checked; an end with an imaginary
  mode is displaced along it and minimized again, up to three times (`mepd.minimize`). What the check found
  is recorded per end (`mepd.irc_ends.EndCheck`: `status`, `lowest_frequency_cm1`, `n_imaginary`, the two
  limits, `escapes_tried`):
  - `minimum`: no mode below -10 cm⁻¹.
  - `soft_mode`: the lowest mode is still between -10 and -35 cm⁻¹. The IRC is **kept** and that end is
    marked: it is the structure the minimization stopped on, not a verified minimum. In the 314 recorded
    cases these were loose complexes of 2-4 molecules whose Hessian is noisy along the molecules' relative
    motion; 267 of the 268 recomputed with an analytic Hessian were clean minima. Before, such an IRC was
    thrown away and its TS counted as failed.
  - `not_minimum` (a mode below -35 cm⁻¹) and `unminimized` (the minimization did not converge): the IRC
    fails as before; `ts/<label>_irc_failed.txt` gives the reason and, on a further line (`irc ends: ...`),
    both ends' checks.
  - `not_checked`: the ends were not minimized (QM/MM).

  Where to read it: `ts/<label>_irc_ends.json` beside `ts/<label>_irc.xyz` (`first` and `last`, the IRC
  file's first and last structure; written for clean ends too, so a missing file means a run from before the
  record); `irc_ends.json` in each classified step's folder (`channel_<k>/`, `step_<n>/`, ...), which
  `mepd.read_channels` gives as `step.irc_end_soft` (true, false, or None without the record) and
  `step.irc.end_checks`; `irc_end_checks` per transition state in `searches.json`; and `n_irc_soft_ends` in
  `stats.json` (IRCs kept with a marked end). In Python, `mepd.irc(...).end_checks`.
- Every leaf is TS-optimized and followed by an IRC, also in parallel. A
  TS's classification comes from the **connectivity of its IRC endpoints,
  not from the mapping that seeded it**:
  - `channels/`: a single step from reactant to product;
  - `alternate-channels/`: multistep routes;
  - `offtarget-exit-channels/`: steps from which the product is never
    reached.
  An IRC whose two ends are one species with the same atoms bonded (a
  conformer change) is no step. With other atoms bonded it is a step of an
  identity reaction (`mepd.compare.same_atoms_bonded`): a channel when the
  pair itself is that identity reaction, and not reported otherwise.
- **What became of every leaf** is in `stats.json` under `yield`, for the
  whole output folder: `n_pairs`, `n_path_searches` (queued by this run),
  `n_path_searches_run` (pair folders with a finished search), `n_leaves`
  (transition-state guesses), `n_ts_optimized` / `n_ts_failed`,
  `n_irc_done` / `n_irc_failed` with `irc_failed_reasons` (each reason from
  the `<label>_irc_failed.txt` notes, numbers taken out, with its count),
  `n_irc_one_species` (both IRC ends are one species: no reaction),
  `n_steps` (IRCs joining two species), `n_steps_joining_start_and_end`,
  `n_distinct_ts` and `n_distinct_ts_joining_start_and_end`. The log's last
  line gives the same three kinds of loss apart: failed optimizations,
  failed IRCs, IRCs ending in one species.
- **The same TS found more than once** is merged
  (`mepd.compare.same_transition_state`): two TSs of one step are the same
  when their energies agree within 0.1 kcal/mol and every interatomic
  distance agrees within 0.2 Å, the distances sorted within each element
  pair (all C–C, all C–H, ...). That list does not change with the atom
  numbering, the orientation or the handedness, so a relabelled copy and a
  mirror image are the same TS, and no bond perception is needed at the
  half-formed bonds. A class is every TS joined to another of the class by
  such a match, so the classes do not depend on the order of the searches.
  Each class is written as its lowest member, and classes are numbered
  lowest first: `channel_0` is the lowest TS of the pair, `step_<n>/ts.xyz`
  the lowest of its step. The two numbers are fixed; `chain_inputs.node_ene_thre`
  and `node_rms_thre` (for minima and path splitting) play no part.
- Species are compared by **connectivity and stereochemistry**
  (`_connectivity_matches`), so cis/trans and E/Z isomers are different
  species. A TS from cis-3,4-dimethylcyclobutene to the (E,Z) diene is a
  channel; a TS from the *trans* isomer to the (E,E) diene, found while
  aiming for (E,E), is an off-target exit. Only the step-6 mechanism key is
  stereo-blind.
- Stereo SMILES can't express E/Z for a double bond inside a ring of 3–7
  atoms, so species comparison also requires the same number of **trans or
  twisted small-ring alkenes**: ring C–C=C–C dihedral above 60°, measured
  from each structure's own geometry. Without that check, an antarafacial
  Diels–Alder TS leading to trans-cyclohexene (ring dihedral about 90°,
  54 kcal/mol above cyclohexene) was classified as a channel to ordinary
  cyclohexene.

## Level of theory: closed-shell only

Every run uses one fixed charge and multiplicity (singlet, restricted, for
all the examples). Routes through open-shell intermediates don't exist on
that surface, so no amount of candidate generation will find them. An
example is the stepwise diradical Diels–Alder, through hex-1-ene-3,6-diyl.
What does get found, the concerted [4+2], and a stepwise [2+2] to
vinylcyclobutane followed by a rearrangement, is only the closed-shell part
of the picture.

## 10. Barriers

Every barrier is measured from **the lowest reactant-side structure found
anywhere**: sampled conformers, IRC endpoints, and separated fragments. A run
reports the part of that it holds itself, its **barrier zero**: the lowest of
its sampled start conformers and of the IRC ends that are the start species
(the ends the classification puts in the start's class; electronic
energies). It is in `stats.json` under `barrier_zero`: `energy_hartree`,
`source` (`start_conformer` with its index in `conformers/start.xyz`, or
`irc_end` with the transition state's `label`, which end of the IRC, `first`
or `last`, and the IRC file), and `lowest_start_conformer_hartree` beside
it. The barrier zero is only reported; no search reads it. When
comparing runs (for example different backends), use the lowest over all of
them. A barrier measured from the conformer a search happened to start from
can be made to look small by starting from a strained conformer.

## Validation so far (g-xTB)

| system | channels found | cost |
|---|---|---|
| Claisen, allyl vinyl ether → pent-4-enal (RDKit, K=3) | chair 32.8, boat 37.7, [1,3] 69.8 kcal/mol | 6 path searches, 153 s on 12 workers |
| Methyl acetate + water → acetic acid + methanol | lowest 51.3 kcal/mol, same for both backends | — |
