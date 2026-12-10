# MAPPA as an opt-in atom mapper for channel searches

Branch `feature/mappa-mapper`, from v0.0.1 (0ba55c6, the channels paper's code). Not merged and not pushed;
landing needs Jan's build OK.

## Where it enters

A channel search with atom mapping (`mepd channels`, `mepd.channels`) turns every conformer pair into one path
search per mechanism in `channel_search._expand_pairs_by_mechanism`, which calls
`atom_mapping_selection.select_per_mechanism`, which calls `atom_mapping.suggest_mechanism_candidates`.
The option changes one step of that last function: where the base mappings come from.

- `mapper = "slap"` (default): SLAPMapper's equal-minimal-cost results, as before. The code path is
  unchanged.
- `mapper = "mappa"`: MAPPA's mappings with at most `mappa_event_slack` bond changes above its fewest
  (`mepd/mappa_mapper.py`). If two mappings are one mechanism by `_EditCount.same_mechanism`, only the one
  with fewer changes is kept.

Everything after that step is shared by both mappers:
- each base's symmetry variants (`expand_mapping_fully`);
- the mechanism keys (`_route_keys`);
- the given numbering added as a mechanism of its own when the mapper lacks it (`select_per_mechanism`);
- the per-mechanism pair choice and pair_mechanisms.json.

`mepd run`'s single-mapping check (`suggest_atom_mapping`, `check_atom_mapping`) and SMILES mapping
are not affected.

## Settings and defaults

| Where | Name | Default |
|---|---|---|
| profile `[atom_mapping_inputs]` | `mapper` = `"slap"` or `"mappa"` | `"slap"` |
| profile `[atom_mapping_inputs]` | `mappa_event_slack` (int, bond changes above the fewest) | `2` |
| `mepd channels` / `ChannelsOptions` | `--atom-mapping-mapper`, `--mappa-event-slack` | None (the profile's value) |

The CLI options follow `--atom-mapping-rmsd-window`: None leaves the profile's value in place.

The default output is byte-identical to v0.0.1.
- `tests/test_mappa_mapper.py` compares the mechanism step on three pairs against a golden that 0ba55c6's own
  code wrote in the paper's image (mepd-paper ...-20261202v001nosella): Claisen, RXN_0000000001 and
  RXN_0000000002, with the final run's settings.
- It checks pair_mechanisms.json, the path searches and every product structure.
- In that image the check is byte for byte. There, v0.0.1 and this branch also wrote identical files with and
  without the paper's numerics environment.
- Elsewhere the endpoint-RMSD scores may differ in the last digit through numpy/BLAS (1.5e-16 relative on a
  laptop venv), so they are compared to 1e-12 and every other byte exactly.
- The test passes with MAPPA hidden; the two MAPPA tests are then skipped.

Two new fields appear in the dumps of `AtomMappingInputs`, which are `mepd default-inputs` and the RunInputs
summary. No search output file contains them.

## Bond-order input

MAPPA receives the 0/1 adjacency of mepd's own bond graphs (`structure_to_molecule`, OpenBabel). These are
the graphs SLAPMapper (binary) and the mechanism key read.

**Why 0/1:**
- One MAPPA event is then one bond broken or formed, which is mepd's bond change.
- MAPPA's U is then directly comparable with SLAPMapper's fewest count.
- With OpenBabel's 1/2/3/1.5 orders, order changes (C=C to C-C) would count as events, but mepd's mechanism
  key does not treat them as bond changes.
- No xTB Wiberg bond orders are used.

**Consequence:** for any atom bijection, the number of bonds broken plus formed is
|E_start| + |E_end| - 2|kept|. Every mapping of one pair therefore has the same parity, the U+1 level is
always empty, and `mappa_event_slack = 2` is the next level up.

**Exact counts:** MAPPA's event model only windows the mappings.
- Decoding runs at `mappa_event_slack + 4`. On the valid Reaction-QM pairs, MAPPA's model count exceeded the exact count by at most 4.
- Every returned witness is counted again with mepd's exact `_EditCount.cost`, and the slack is applied to
  that exact count.

## MAPPA settings and pin

- MAPPA's README standard settings: `iso_tolerance` 2.0, one seed, `branch_limit` 100, both directions,
  single-edge sweep, decoding `fragment_seconds` 5 (MAPPA's default).
- Pin: MAPPA-AAM commit ec340a9f4113c0f92c86ca08d99f06d0dc14a2a8 (package version 0.2.0).
- MAPPA is not a dependency in pyproject.toml. It is an optional import, like slapmapper before the `aam`
  extra, and it needs its native engine built (`src/mappa/mappa_core/native/build_engine.py`).
