# Generative models in mepd (design draft, 2026-12-08)

Status: draft for Jan. Built so far (branch `generative-interface`, `mepd/generative/`, `mepd generate`): the
request and response folders, the model file, the command and import-path runners, and task `ts` with its check
and the geodesic baseline; and the path method `MODEL-TS` (a model's TS guess in place of FSM-TS's string, FSM-TS's
checks after it, FSM-TS as the fallback). `mepd generate request --from-channels DIR` writes a channels run's ends, TSs, IRC
paths and barriers as pieces, with the default objective of lowering the highest step's barrier. The endpoint runner, the other tasks' checks, `bench` and the web part are not built.
Worked adapters for three published TS generators are in `docs/generative/` (Drift-React, MolGEN, ReCurveflow): each is one script run in the model's own environment plus a model file.
A structure's `energy_kcal` and the request's `level` are not filled yet. Owed before any merge: manual page,
llms.txt line.

## Goal

Any generative model can be plugged into mepd and tested on our workflows the day it comes out. On every page, the
user picks pieces (an endpoint, a TS, a path, a network), asks for something, and mepd sends those pieces to the
model as its context. What comes back is checked by the calculations mepd already runs.

## 1. The context bundle

One versioned format, written as a folder: `request.json` plus one xyz file per structure. The folder is what a
model receives, whatever way it is run. A user can also download it, run a model by hand, and upload the answer.

`request.json`:

| Field | Content |
|---|---|
| `schema` | `mepd.generate/1` |
| `task` | what is asked (section 2) |
| `pieces` | the selected context, each with an `id`, a `kind` and a `role` |
| `objective` | the target, for tasks that optimize something |
| `constraints` | allowed elements, largest size, atoms to keep fixed |
| `n`, `seed` | how many answers, and the random seed |
| `level` | the method the energies in the bundle come from |

Piece kinds:

| Kind | Holds |
|---|---|
| `structure` | one geometry (xyz, Å), charge, multiplicity, SMILES, role `reactant`, `product`, `ts`, `intermediate` or `molecule` |
| `pair` | two structure ids in one atom order, with the mapped reaction SMILES when mepd has it |
| `ts` | a TS structure, its imaginary mode, and its IRC end structures |
| `path` | ordered frames with energies and path length, and which frame is highest |
| `network` | species, steps (each with its TS and barrier), conditions (temperature, solvent) |
| `atoms` | atom indices the user highlighted in another piece |

Every structure carries both 3D (xyz) and 2D (SMILES), because models differ in what they read. Energies are in
kcal/mol above the bundle's stated zero, by the barrier floor rule (lowest reactant conformer).

The network piece is built from the web workspace or a `NetworkModel`. mepd has three different `network.json`
formats today, and the bundle uses none of them directly.

## 2. Tasks

| Task | Needs | Returns | mepd's check |
|---|---|---|---|
| `ts` | pair | TS guesses | TS optimization, one imaginary mode, IRC, ends match the pair |
| `path` | pair | paths (frames) | path refinement, then the `ts` check on its highest point |
| `products` | structure | product structures in the same atom order | path search to each product, barrier |
| `conformers` | structure or ts | geometries | minimize, same species, energy against mepd's own pool |
| `molecule` | ts, path or pair, plus an objective | molecules (SMILES or xyz), optional placement | build the complex, rerun the step with it, compare the barrier with the baseline |
| `network-target` | network, plus an objective | molecules or condition changes | carry the change through the network, rerun kinetics, compare the product's yield |

Objectives so far: `lower_barrier` (of a named step, by how much), `favor_product` (a species id in the network).

`molecule` is the "generate a catalyst that lowers this barrier" request. `network-target` is the network screen's
request. I know of no public model that reads a whole network today. The format still carries it, so such a model
fits when one appears.

## 3. What a model declares

Each model is one entry, the same pattern as the network generators and the retro proposers:

- name, label, summary;
- tasks it answers, and the piece kinds it needs for each;
- what it reads (3D, SMILES, atom maps required or not) and its limits (elements, atom count, charge);
- how it runs (section 4), and whether it needs a GPU;
- install hint, license, references. Every model used is cited in the results.

The web lists a model for a selection only when the selected pieces cover what it needs.

## 4. How a model runs

Model code rarely installs next to mepd (other torch, other numpy). So running outside mepd's process is the
normal case:

| Way | Use |
|---|---|
| command | a command that takes the bundle folder and writes `response.json` plus xyz files. It runs in the model's own environment. This wraps any published inference script in about 30 lines. |
| endpoint | a local HTTP address that accepts the bundle as JSON and returns the response |
| import path | `pkg.mod:func(request) -> response`, for quick tests inside mepd's environment |
| by hand | download the bundle, upload a response |

`response.json` lists answers. Each has an output kind (`ts_guess`, `path`, `product`, `conformer`, `molecule`),
its files, the model's own score if it has one, and the model's name, version and seed.

## 5. From answer to result

An answer stays a proposal until its check passes. The checks are existing mepd code:

- TS guess: `find_ts`, `irc`, `connects`.
- Products: the network expansion's external proposals, then connect.
- Molecule: `complexes.build` or the Design tab's place edit, then the step rerun, both barriers from the lowest
  reactant.
- Network target: `network_variants.propagate`, then kinetics.

Every run writes a score table: answers given, answers that pass, barrier against the reference, calculations
spent. `mepd generate bench` runs a model over a reaction set and writes the same table, with mepd's own method
(for `ts`, the highest geodesic frame) as the baseline row. That is the "test it immediately" part.

## 6. Web

- A Generate panel beside the selection. It shows the pieces as chips, each with a switch, so the user sees and
  controls what the model gets. A "Show request" link opens the exact bundle.
- Channels results: clicking an endpoint, a TS or a path adds that piece.
- Network view: a "whole network" piece, plus a product to favor.
- Answers arrive as proposals with their check status, and can be added to the workspace like other results.

Gaps to close first: web operations have no path or network target, and the results page keeps its selection
inside each component. Every web job is a `mepd` command, so the command line comes first.

## 7. Rules carried over

- Off by default. No existing default or paper result changes.
- Local inference only, as decided for retrosynthesis, unless Jan says otherwise here.
- Weights under non-commercial licenses are installed by the user and never bundled.
- Import paths and endpoint addresses are blocked on the public demo.
- A new web operation gets its demo decision, references topic, result reader, CHANGELOG entry and manual page.

## 8. Order of work

1. The bundle, the model entry, the command and import-path runners, `mepd generate` for task `ts` with the
   geodesic baseline as the built-in model, and the score table.
2. Web: the Generate panel on channels results for `ts`.
3. `molecule` with `lower_barrier`.
4. `products`, `path`, `conformers`.
5. Network piece and `network-target`.

## Open, for Jan

- Does "local inference only" hold here?
- After `ts`, is `molecule` the next task?
- Which published models do you want wired first? My survey of them was stopped by the model's safeguards, so
  this draft names none.
- Protein and binding-site conditioning is left out of this draft. Say if you want it in scope.
