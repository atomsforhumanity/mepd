# Reaction channels

Reaction channels finds the transition states of one reaction: not only the
one a single path search happens to cross, but the others that the two ends'
conformers and atom mappings lead to, each checked by an IRC.
**Reaction channels** in the rail (or `/channels`; **Start** on Home opens it
with the reaction typed there) takes you through it step by step, so you can
see and choose what gets searched.

The guided setup draws both ends in one 3D scene: reactant conformers on the
left, product conformers on the right, each at a height set by its energy above
that end's lowest conformer.

## What goes in

A reaction SMILES, `reactants>>products`, with the molecules on a side joined
by dots: `C=CCOC=C>>C=CCCC=O`, or `CC=O.O.O>>CC(O)O.O` for a hydration with a
second water. Names such as water work too. Under **More** you can upload your
own geometry for each end (.xyz) instead.

To draw the reaction instead, use **Draw** in the rail ([ReShiki](reshiki),
a drawing editor by Ameyanagi and contributors), then **Send to › Reaction
channels**.

A reaction path keeps every atom, so both sides must hold the same atoms and
the same total charge; the page says what differs and goes no further until
they match.

**Spin.** The whole search runs on one surface: both ends, every path and every
TS have the same multiplicity. By default it is the reactants' own (O₂ written
`O=O` counts as a triplet); **Lowest** or a number are under More.

## Conformer changes

With the same molecule on both sides there is no reaction to find, and the
page stops there. Turn on **Conformer changes** to search between that
molecule's conformers instead. Both ends share one pool, each pair of different
conformers is searched once (a pair's mirror image counts as the pair), and
every TS whose IRC joins two different conformers is a result. A step that only
exchanges equivalent atoms, such as a methyl turning by 120°, is kept and
marked. Conformers are told apart as the pools tell them apart (snap-RMSD below
the dedup RMSD; mirror images are different conformers), and barriers are
measured from the lowest conformer found.

A SMILES or a drawing has no conformation, so the search covers the sampled
conformers, not a pose you drew. Two .xyz files of one molecule search from
the first conformer to the second, with direct, multi-step and off-target
steps as for a reaction. On the command line: `mepd channels --conformer-changes`.

## Conformers

**Find conformers** samples each end's conformers (RDKit by default, or CREST,
slower and more thorough), minimizes them at the compute profile's level of
theory, and removes duplicates. The step shows its settings: the sampler, how
many conformers to keep per end (0 keeps them all), **Which ones are kept**
when more are found (**Most different**, the default, spreads the kept ones
over the conformational landscape; **Lowest energy** keeps the most stable),
an energy window and the profile. The rest (embeddings, the duplicate cutoff,
the seed, CREST's options) are under **All conformer settings**. The input
structure is always kept; with Most different, the lowest conformer the
sampler found can be left out.

**Where these numbers come from** then lists, for each end, how many
conformers were embedded, fell in the energy window, were distinct, were kept,
were lost in minimization (relaxed into a minimum already kept, or into another
molecule), and how many the mirror-image step merged or added. When one end is chiral and
the other is not, each conformer of the achiral end is also kept as its mirror
image, since the chiral partner meets the two differently: 5 conformers kept
can become 10. You can leave the page while it runs; its address brings you
back.

Then look at them before anything is compared. Under the scene, the selected
reactant and product conformers sit side by side in two viewers you can turn and
zoom, each over a strip of every conformer of that end sorted by energy; click
a tile, step with ‹ ›, or click a conformer in the scene. The conformers are
turned onto each end's lowest one, so stepping through them keeps the view.
**Leave out** drops one from what gets compared; **Leave out conformers above
… (kcal/mol over their end's lowest)** drops many at once. Barriers are still
measured from the lowest reactant conformer, even one you left out.

**Compare N pairs** then compares every kept reactant conformer with every kept
product conformer, mechanism by mechanism (next step): seconds for tens of
pairs, minutes for hundreds. **Stop** while it compares keeps the conformers, so
you can leave out more and compare again.

By default every kept reactant conformer is paired with every kept product
conformer. **Advanced: pair each conformer with its partner built** (under How
pairs are compared) instead pairs each kept conformer with the other end built
in its frame: the product in each reactant conformer's, the reactants in each
product conformer's (each atom where it is, the new bonds pulled to length,
minimized; bonds that break are kept at least 3.2 Å apart while it first
relaxes, so separate pieces do not fall back together). Each pair then starts
where it reacts. It is for reactions whose sampled ends are far from reacting:
butadiene + ethene's lowest conformer is s-trans, which cannot close the ring
in one step, while the reactants built from cyclohexene are s-cis butadiene
over ethene. Built pairs do not make the search certain: on butadiene + ethene,
one run's built pairs reached the concerted Diels-Alder TS (26.3 kcal/mol,
g-xTB) and another's only routes in steps. Built pairs are few, so all are
proposed as paths; their ranking (the energy along an unrelaxed interpolation)
is a rough guess. On the command line: `--pair-from start+end
--build-keep-apart`.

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

**How pairs are compared** shows the ranking used for each mechanism's pairs,
as cards: **Snap + GI + xtb** (the default: how far the atoms move, each pair
numbered the way whose interpolated path peaks lowest on GFN2-xTB),
**Endpoint RMSD** (how far the atoms move, nothing else), **GI path** (the
length of a smooth interpolation between them) and **Filtered GI path**. Pick
one before comparing; a comparison made with other settings asks to be made
again.

## Paths

Each mechanism's pairs are tried in the order of the comparison's ranking,
lowest first (the step names it, and each pair shows its score), with pairs
that would have to turn a partner over to its other face last. This is a search order, not a
barrier estimate: the closest fit is the cheapest guess, and the lowest TS
often comes from a pair further down. On the Claisen, the chair TS (32.8 kcal/mol)
came from the [3,3] shift's 3rd closest pair; the first two crossed a TS at
62.2.

The page proposes the 3 closest pairs of each mechanism (**Per mechanism**,
under More, and an overall cap). On each proposed path:

- **Swap** replaces it with the next closest pair of that mechanism;
- **Lock** keeps it when you change the numbers.

Clicking a path shows its two conformers in the viewers. To add a path of your
own, select a reactant and a product conformer (in the strips or the scene):
the box under the list gives that pair's place in each mechanism's order and
an **Add** button for each.

**Run** searches exactly these paths in one calculation: each path search,
split at any intermediate it crosses and each piece searched again; every TS
optimized and followed by an IRC. The IRC's ends decide what each TS is:

- a **channel**, one step from the reactants to the products;
- a step of an **alternate channel**, a route through intermediates;
- an **off-target exit**, a step to species that do not lead to the
  products.

The same TS found by several paths is kept once. Barriers are measured from
the lowest reactant structure found anywhere in the run, so a strained
starting conformer cannot make a barrier look small.

The page stays with the run. Each path search is drawn in the scene as a chain
between its two conformers, redrawn as it relaxes: its images sit along the
line between the two ends, raised by their energy above that line (high first
guesses level off at the top; the numbers are in the list). Click a chain, or
**Open** in the list, for that search on the run's Live tab. When the run is
done, the page shows what the run found, as its Results tab does: every route
to the product (a direct channel, or a route through intermediates), lowest
first, each as high as its highest TS. The scene draws them side by side at
their energies, the lowest in front, with the selected one's numbers and TS
structures; click one, in the scene or the list, for its steps (ΔE‡ from the
species before each step, TS from the lowest reactant structure). **Open** on
a step shows its TS and IRC on the Results tab.

A channel, or a step of a route, often holds TSs from several path searches.
Those that are different structures are its **TS conformers**: on the
Claisen, the lowest channel's chair TS at 32.8 kcal/mol and a second at 37.7.
Two searches count as one conformer when their energies agree within
0.1 kcal/mol and their geometries match (a mirror image counts as the same).
The step's TS energy is its lowest conformer's. The list shows each with how
many searches reached it, and the scene draws the others as beads above the
lowest, at their own energies; pick one to see it. The Results tab lists them
on the channel's entry. Bonds being made and broken are drawn dashed. The path searches, and where
each led, are folded under the list. **Choose other paths** goes back to the
list of paths with these ones locked in.

Every calculation the setup starts links back to it from its own page
(**‹ Reaction channels setup**), and the first step lists your earlier setups
to continue. **Sample more paths** on a run's page searches more pairs later.

On the command line, the same run is `mepd channels --pools-only` (the conformers), then
`--conformers-only --pairs-per-mechanism 0 --keep-conformers keep.json` with
that run's `conformers/start_pool.xyz` and `end_pool.xyz` as `--start-pool` and
`--end-pool` (the comparison), then the same pools and keep list with
`--search-pairs paths.json`, where `paths.json` lists `{"start", "end",
"mechanism"}` entries of the comparison's `pair_mechanisms.json`
(`start_conformer`, `end_conformer`, `mechanism`).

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
