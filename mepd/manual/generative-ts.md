# TS guesses from ML models

Generative models trained on reactions can propose a transition-state geometry
from a reactant and a product in a few milliseconds to a few seconds. mepd
treats every such guess as a proposal. Each one is optimized to a TS at the
session's level of theory, must have exactly one imaginary mode, and is
followed by an IRC whose two ends are minimized and compared with the pair.
Only then does it count.

There are two ways to use a model:

- **Transition state › ML model guess** (`mepd generate ts`): ask a model for
  several guesses between two structures and see what each one became.
- **ML model + TS check** as a profile's path method (`MODEL-TS`): the model's
  guess takes the place of the freezing string inside FSM-TS, so the recursive
  search, channels and network expansion can all use it.

## What a model receives

mepd writes the request as a folder (`mepd.generate/1`): `request.json` plus
one xyz file per structure. For a TS guess it holds the two ends in **one atom
order**, with charge, multiplicity and SMILES, the number of guesses asked for
and a random seed. A model answers with `response.json` and one xyz file per
guess. The same folder can be written with `mepd generate request`, run by
hand anywhere, and checked with `mepd generate check`.

Atom i of the reactant must be atom i of the product. The models read the pair
as "these atoms move from here to there", so the atom mapping is the reaction
being asked about. A wrong mapping asks for a different reaction. Renumbering
both ends the same way does not change what the models compute; it only
changes which random numbers a sampling model draws.

## The check

For every guess (`mepd/generative/check.py`):

1. TS optimization at the session's level (`mepd.find_ts`, the engine's TS
   optimizer).
2. Exactly one imaginary mode.
3. IRC from the TS, both ends minimized.
4. The ends compared with the pair, by bonding and stereochemistry
   (**Compare stereochemistry** off: bonds only).

The result page sorts the guesses by what they became:

- **joins the pair**: the IRC ends are the two given structures.
- **joins the pair's mirror image**: the ends are the enantiomers of the
  given ones. The TS has the same energy as its mirror twin.
- **same species on both sides**: a conformer change, or a rearrangement that
  returns the same molecules.
- **joins other species**: a real TS, of another reaction.
- **no TS**, **not one imaginary mode**, **IRC failed**: the guess did not
  survive the check.

A guess that gave a TS appears three times: the TS, its IRC (drawn from the
pair's start), and the guess as the model gave it. Any other guess appears
once, as the model gave it. Barriers are
measured from the start as given, so optimize both structures at the session's
level first if the barrier should start from a minimum.

## Models

A model is a `.toml` file in `~/.config/mepd/generators/` (`mepd generate
models` lists them). It names the model, the tasks it answers, what it reads,
its license and references, and how it runs: a command in the model's own
Python environment (`{request}` and `{response}` are the two folders), or an
import path `package.module:function`. Most model code needs its own versions
of PyTorch and friends, so the command form is the usual one. Worked adapters
for three published models are in the repository's `docs/generative/`.

| Model | How it guesses | Cost per reaction | Trained on |
|---|---|---|---|
| Geodesic (built in) | The highest frame of a geodesic interpolation | well under a second | nothing; a baseline |
| Drift-React | One network pass gives a 10-frame path; every interior frame is a guess | about 14 ms (17 atoms) | Transition1x |
| ReCurveflow | Integrates a flow from reactant to product and back; the TS is read at the midpoint | about 0.2 s | Transition1x |
| MolGEN | Integrates a flow from noise; each sample is a guess | about 1 s per sample | Transition1x and RGD1 |

Times are on an RTX 5090 laptop GPU, after the model has loaded. Drift-React and ReCurveflow are deterministic, so their
guesses are frames of one output. MolGEN's are independent samples, and the
seed changes them. Transition1x holds single elementary reactions of up to 7
heavy atoms of C, N and O.

Loading takes from about 2 s (MolGEN) to about 11 s (Drift-React) per job.
Weights are never bundled with mepd. Each model's license is in its model file
and shown with its results. MolGEN's released weights carry no license of
their own.

## What to expect

On one elementary step the models do well. On the two steps of the oxy-Cope
rearrangement given one at a time (17 atoms, g-xTB), MolGEN reached the right
TS in 8 of 8 guesses for both steps (half of the Cope ones as its mirror image).
Drift-React and ReCurveflow reached it in 6 of 8 for the Cope step and 2 of 8
for the keto–enol step.

Given only the two ends of a reaction with several steps, a guess rarely lands
on a TS of the known route. Of 48 guesses on the oxy-Cope and a neutral Dakin
oxidation (28 atoms), 2 did. Most guesses still optimized to a real TS, and 12
of them joined the reactant or the product to another species. Two of those,
from different models, chain into an oxy-Cope route through propene and
acrolein whose highest TS lies below the known route's.

## ML model + TS check (MODEL-TS)

For each piece of a path search, MODEL-TS asks the model for **Number of
guesses** guesses (`n_guesses`) and tries them in the model's order. Each goes
through FSM-TS's own check: TS optimization, one imaginary mode, a pseudo-IRC
(a push both ways along the imaginary mode and two minimizations). The verdict
is one of three. If both sides reach the piece's ends, the piece is one step. If
either reaches a new minimum, the piece is split there and the recursive search
goes on. Otherwise the guess is rejected and the next one is tried.

When every guess is rejected, the piece goes to the **Fallback**: FSM-TS by
default, which can itself fall back to GSM or NEB. `none` leaves the piece
unsolved, which shows what the model does alone. The tree log records which
method made each step (`path_method_used`) and how many guesses the model
gave and which one was kept (`model_run`).

## Limits and possible improvements

- The models were trained on small single steps. Given the two ends of a
  longer reaction, their guess is a single saddle somewhere between the ends,
  and the recursive search splits wherever that saddle's IRC leads. On the
  neutral Dakin oxidation, MODEL-TS with MolGEN built a route whose highest TS
  was 87.5 kcal/mol, where FSM-TS found 44.2. Using a model only for pieces
  already judged to be one step would play to its strength.
- Each job loads the model again. A model kept running between requests would
  save the few seconds of loading per piece.
- Models that read only SMILES, or that answer other tasks (a catalyst that
  lowers a barrier, products of a molecule), fit the same request format but
  have no check yet.
- MolGEN's elements are H, C, N and O; ReCurveflow's add F; Drift-React's add
  S, Cl and Br. A structure with other elements is refused by the adapter.

## References

Under **References › ML TS generators**: Drift-React (Schlama and Schwaller,
2026), ReCurveflow (Baek, Gim and Kang, 2026), MolGEN (Tuo, Chen and Li, Nat.
Commun. 2026) and Transition1x (Schreiner et al., Sci. Data 2022).
