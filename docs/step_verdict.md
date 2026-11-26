# The IRC-driven path search (`step_verdict = "irc"`)

An option of the recursive path search (`mepd run --recursive`, `mepd channels`). It is off by default.

```toml
path_min_method = "FSM-TS"

[path_min_inputs]
step_verdict = "irc"      # "band" (the default): the path method's own check decides, as before
```

## What it does

A recursive search works piece by piece: a pair of structures is searched, and if the path between them is not
one elementary step it is split and the pieces are searched in turn. With `step_verdict = "band"` the path
method decides whether a piece is one step (FSM-TS: its transition state and a pseudo-IRC, then GSM when that
fails). With `"irc"` every piece is one *step* (`mepd.irc_step.run_step`):

1. a string is grown between the piece's two ends (the freezing string of FSM-TS, nothing else of it);
2. the transition state is optimized from the string's highest image, at `mepd ts`'s standard (`[ts_inputs]`:
   one imaginary mode by the engine's Hessian);
3. the IRC is run from it and both IRC ends are minimized and frequency-checked;
4. the two ends say what the piece is:

| the IRC's ends are | the piece |
|---|---|
| the piece's two ends | one elementary step: a leaf with its transition state and IRC |
| one end of the piece and a new minimum | that step is kept as a leaf; the rest (new minimum to the other end) is searched |
| two new minima | the step between them is kept; the pieces either side are searched |
| one end of the piece and a minimum further along the route | a shortcut, kept as a leaf between its own ends |
| anything else (both ends one molecule, or minima that do not help this piece) | `unconnected`: the piece ends there; its transition state and IRC are stored with it |

A transition state that converged with one imaginary mode is never dropped. If the transition-state optimization,
the IRC, or the check of an IRC end fails, the piece ends as failed, with the stage and the reason in the tree
(`tree.json`, `node_<k>_failed.txt` or `node_<k>_irc_failed.txt`).

## Where the TS search starts: `[ts_inputs] ts_starts`

With `ts_starts = n` (default 1), the TS search runs from the string's n highest interior images (equal energies:
the lower index first), each at [ts_inputs]'s settings. Of the valid TSs (exactly one imaginary mode below the
cutoff) the lowest-energy one is kept; energies within 1e-6 Eh are a tie, won by the lower image index. Only that TS
goes on to the IRC and the verdict. If none is valid the step fails at "ts", and the fallback rule applies as
before. Every candidate (image, outcome, energy, imaginary mode) and the chosen image are recorded:
`ts_starts` in node_<k>_step.json and in tree.json's `irc_step`. With 1 the step is exactly as before.

## The first string: `step_string`

`step_string = "fsm"` (the default) grows FSM's freezing string between the piece's ends. With
`step_string = "geodesic"` the string is the geodesic interpolation itself ([gi_inputs] nimages images, nothing
optimized: the path every method starts from, as the network builder's fast TS search uses it), and the TS search
starts from its highest image. Everything after the string (the TS at [ts_inputs], the IRC, the ends, the verdict,
the string-minima split, the GSM fallback) is the same. Nodes record `path_method_used = "geodesic"`.

## The GSM fallback

With FSM-TS's `fallback = "GSM"` (its default), a piece whose step gives neither an accepted step nor a split is
searched once more. The cases, recorded as `fallback_case`: `failed_<stage>`; `same_A` / `same_B` (both IRC ends
the piece's start, or both its end); `same_new` (two new ends of one molecule); `back` (A and a route minimum
behind it, or B and one ahead); `route_minima` (both ends route minima outside the piece). It is the same step with a GSM string in place of the freezing string (GSM's settings from
`gsm_inputs` over GSM's defaults, from the same interpolation, GSM's own step check and early stop off), then the
same transition state, IRC and verdict, the string-minima split included. The piece keeps the GSM step, or the
FSM step when GSM failed and the FSM step had a converged transition state and IRC; the other attempt is kept in
`node_<k>_step.json` (`other_attempt`). Each node records `path_method_used` (`FSM` or `GSM`) and
`fallback_reason` in `tree.json`. If the GSM step also ends that way, the piece gives no route. The fallback step counts as one more path search. `fallback = "none"`: no
second attempt. `fallback = "NEB"`: the second string is mepd's NEB band instead (NEBInputs defaults, then
`neb_inputs`; climbing image, the run's optimizer, its own step check off; an unconverged band is handed over as
it stands, `path.neb_converged = false`), then the same TS, IRC and verdict; nodes record `path_method_used =
"NEB"`.

Where the string itself shows a minimum between two maxima (and the route may still split), the minimum is
minimized and, if it is a new molecule, the pieces either side of it are searched instead.

Molecules are compared by `mepd.same_molecule`: bond graph and stereochemistry, conformers alike. A piece whose
two ends are one molecule is skipped, unless other atoms are bonded at its two ends (an identity reaction,
`mepd.compare.same_atoms_bonded`, as MSMEP since msmep epoch 2): that piece is searched, and its IRC ends are told
apart by which atoms are bonded. An IRC end is judged as `mepd.irc` judges one (`mepd.irc_ends.classify_irc_end`):
a small leftover imaginary mode (-10 to -35 cm^-1) after minimization keeps the end, marked `soft_mode` in its
`end_check`; a larger one fails the step at "ends".

## Limits and budgets

- A route holds at most 8 steps, is split at most 5 levels deep (`recursive_split_max_depth` lowers this), and a
  new minimum is searched from only if it lies below its transition state and at most 150 kcal/mol above the
  lower of the route's two ends.
- `--max-path-searches`, `--search-budget` and Stop & analyze are asked before every step. Each step counts as
  one path search. A step that is running is finished; the pieces not yet searched become leaves that say why.
  A string split that the limits refuse costs a second step for the same piece, so that piece counts twice.
- `--direct-only`: a remaining piece neither of whose ends is the search's start or end molecule is not run.
- Pieces are searched one after another, also with `--parallel`.

## What the tree folder holds

A step between two new molecules (X -> Y, the pieces A -> X and Y -> B searched) is flagged `off_path_step` on
its node and on the piece it came from: it may belong to another channel than the one asked for.

The path of an accepted step (`node_<k>.xyz`, the node's last chain, what `output_chain` joins into the route) is
its IRC: minimized end, IRC, minimized end, in path order. The string it came from (FSM's, or GSM's) is the
node's first chain (its history) and `path` in `node_<k>_step.json`; it is never the step's path. A new minimum
X is the minimized IRC end, for the pieces searched from it and in the route.

The usual files, plus for each node `node_<k>_step.json` (the step's record: verdict, path, transition state,
IRC with both ends and their labels, calculation counts per stage, settings, numerics) and for each leaf
`node_<k>_ts.xyz` and `node_<k>_irc.xyz`. `tree.json` has an `irc_step` entry per node, and `converged` is true
only for a node whose transition state converged and whose IRC and end checks finished.

`mepd channels` and `mepd run --recursive --use-tsopt --irc` take each leaf's transition state and IRC from
there and do not compute them again.

## Settings it uses

Of `[path_min_inputs]`: `step_verdict`, the string's settings (`min_images`, `max_min_iter`, `max_grow_iter`,
`grad_tol`, `barrier_thre`, `tangent`, `tangent_alpha`, `use_xtb_grow`, `distance_metric`, `todd_way`,
`dist_err`, `phi`, `drstep`, `verbosity`), `band_min_drop_kcal` (0.5), `skip_identical_graphs`, `direct_only`,
`recursive_split_max_depth`, `fallback`, `gsm_inputs`. Also `[gi_inputs]`, `[chain_inputs]`, `[optimizer_kwds]` and `[ts_inputs]`.
FSM-TS's other keys (`ts_fmax`, `pseudo_irc_*`, `do_elem_step_checks`, ...) are not used; a profile
that sets one gets a line in the log naming it.

## Where it does not run

The profile is refused with any path method but FSM-TS, with QM/MM or frozen atoms, with a barrier cutoff
(network-aware search) and with `defer_split_pieces`. `mepd run` without `--recursive` and the explorer
(`mepd discovery expand`) refuse it too.

Numerics: `numerics_epoch("irc_step")`.
