# mepd manual

How mepd's features work: what each one computes, the choices made along the
way and why, and what could be done better. The web app links to the
section that explains what you are looking at.

Each page ends with **Limits and possible improvements**. If something here
is wrong, unclear, or could work better for your chemistry, use **Suggest a
change** at the bottom of the page.

## Settings reference

- [Settings reference](settings): every calculation, each setting its form
  shows with its default, and the options mepd keeps at its own defaults
  behind the form (MD time step, smearing, wall force, ...). Written from the
  code, so it covers every feature of this version. Each form links to its
  section (**All settings and defaults**).

## Pages

The site is split into tools, one per kind of question, in the rail down
the left: **Draw** (ReShiki's editor, to draw what goes into the others),
**Reaction channels**, the **Nanoreactor** and **Reaction networks**
(experimental). The **Workbench** holds everything else on one canvas.

- [Explore](explore): the network map, with one arrow per step, columns by
  the easiest way in, a barrier filter, and each molecule's neighbourhood.
- [Orbitals](orbitals): the whole system's HOMO and LUMO, and each
  molecule's own orbitals and how they overlap (fragment orbitals).
- [Add a molecule](add-molecule): what one more molecule in the flask (a
  possible catalyst, an additive) does to a product you want more of.
- [Reaction channels](channels): every transition state of one reaction its
  conformers and atom mappings lead to, each checked by an IRC; set up step by
  step, choosing the conformers, mechanisms and paths that get searched.
- [Nanoreactor](nanoreactor): a box of the molecules you choose (SMILES,
  how many, charge, spin), run on its own or steered by hand.
- [TS guesses from ML models](generative-ts): generative models (Drift-React,
  MolGEN, ReCurveflow, or any model file) propose TS guesses between two
  structures; each is optimized, checked by IRC and sorted by what it joins.
  The same models can stand in for the freezing string (ML model + TS check).
- [Network expansion](network-expansion): growing a reaction network in four
  stages -- grow, connect, steer, run -- and what each choice does.
- [Drawing with ReShiki](reshiki): the Draw tool, ReShiki's editor by
  Ameyanagi and contributors, what Send to does with a drawing, and the
  licence.
- [Transition-state conformers](ts-conformers): sampling a TS's other
  arrangements around its reacting core, held fixed, and TS-optimizing each.
