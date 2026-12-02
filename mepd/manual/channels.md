# Reaction channels

Reaction channels finds the transition states of one reaction: not only the
one a single path search happens to cross, but the others that the two ends'
conformers and atom mappings lead to, each checked by an IRC. The reaction box
on the first screen (**Find its TSs**) runs it with the default settings.
**Path › Reaction channels** (or `#/channels/new`) takes you through it step
by step, so you can see and choose what gets searched.

The guided setup draws both ends in one 3D scene: reactant conformers on the
left, product conformers on the right, each at a height set by its energy above
that end's lowest conformer.

## What goes in

A reaction SMILES, `reactants>>products`, with the molecules on a side joined
by dots: `C=CCOC=C>>C=CCCC=O`, or `CC=O.O.O>>CC(O)O.O` for a hydration with a
second water. Names such as water work too. Under **More** you can upload your
own geometry for each end (.xyz) instead.

A reaction path keeps every atom, so both sides must hold the same atoms and
the same total charge; the page says what differs and goes no further until
they match.

**Spin.** The whole search runs on one surface: both ends, every path and every
TS have the same multiplicity. By default it is the reactants' own (O₂ written
`O=O` counts as a triplet); **Lowest** or a number are under More.

## Conformers

**Find conformers** samples each end's conformers (RDKit by default, or CREST,
slower and more thorough), minimizes them at the compute profile's level of
theory, and removes duplicates and mirror images. Under More: how many to keep
per end (a larger pool is thinned to its most different conformers, never cut
at the low-energy end; 0 keeps them all), an energy window, and the profile.

The same run then compares every reactant conformer with every product
conformer, mechanism by mechanism (next step). It takes seconds to minutes for
small molecules, up to about an hour for flexible ones; you can leave the page,
and its address brings you back.

Click a conformer to leave it out; its pairs leave the choices below.

## Mechanisms

For each pair of conformers, every way the reactant's atoms can become the
product's with the fewest bond changes (SLAPMapper) is found, and the mappings
that break and form the same bonds are one mechanism. Each is drawn on the
reactant: bonds that break red, bonds that form green and dashed. A Claisen
rearrangement has two: the [3,3] shift (drawn as a six-membered ring) and a
[1,3] shift (a four-membered one). Untick one to leave it out.

**Look for more mechanisms** (under More) also tries relays and exchanges
through other molecules (a catalyst, a water), at most two more bond changes
per swap, and compares the pairs again.

## Paths

Each mechanism's pairs are tried in order of how little the atoms move between
the two conformers (the aligned endpoint RMSD), with pairs that would have to
turn a partner over to its other face last. This is a search order, not a
barrier estimate: the closest fit is the cheapest guess, and the lowest TS
often comes from a pair further down. On the Claisen, the chair TS (32.8 kcal/mol)
came from the [3,3] shift's 3rd closest pair; the first two crossed a TS at
62.2.

The page proposes the 3 closest pairs of each mechanism (**Per mechanism**,
under More, and an overall cap). On each proposed path:

- **Swap** replaces it with the next closest pair of that mechanism;
- **Lock** keeps it when you change the numbers;
- **+ Pick my own**: click a reactant conformer, then a product conformer.

**Run** searches exactly these paths in one calculation: each path search,
split at any intermediate it crosses and each piece searched again; every TS
optimized and followed by an IRC. The IRC's ends decide what each TS is:

- a **channel**, one step from the reactants to the products;
- a step of an **alternate channel**, a route through intermediates;
- an **off-target exit**, a step to species that do not lead to the
  products.

The same TS found by several paths is kept once. Barriers are measured from
the lowest reactant structure found anywhere in the run, so a strained
starting conformer cannot make a barrier look small. The run opens on its own
page; **Sample more paths** there searches more pairs later.

On the command line, the same run is `mepd channels --start-pool A --end-pool B
--search-pairs paths.json`, where `paths.json` lists `{"start", "end",
"mechanism"}` entries of an earlier `--conformers-only --pairs-per-mechanism 0`
run's `pair_mechanisms.json` (`start_conformer`, `end_conformer`, `mechanism`),
with that run's `conformers/start_pool.xyz` and `end_pool.xyz`.

## Limits and possible improvements

- **One spin, one charge.** Routes through intermediates of another spin (a
  stepwise diradical cycloaddition, a spin crossing) are not on the surface
  searched.
- **Mechanisms come from minimal bond edits.** A route that needs more bond
  changes than the fewest possible is tried only through Look for more
  mechanisms.
- **The closest fit is a guess.** It ranks how far atoms move, not the barrier;
  searching more pairs per mechanism is the way to be sure.
- **A TS whose IRC does not reach two minima is not counted.** A nearly
  barrierless step (a fast proton transfer) can fail this check and leave a
  route unconnected.
- **Comparing pairs grows with conformers.** Flexible molecules with many
  equivalent hydrogens multiply the mappings to score.
