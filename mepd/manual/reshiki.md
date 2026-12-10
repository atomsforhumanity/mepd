# Drawing with ReShiki

**Draw**, the first tool in the rail, is ReShiki, a free chemical drawing
editor made by Ameyanagi and ReShiki contributors. You draw molecules or a
reaction scheme there, then send it to Reaction channels, the Nanoreactor
or Reaction networks.

## What ReShiki is

ReShiki is a chemical structure and reaction-scheme editor in the style of a
desktop drawing program, written in Rust and compiled to WebAssembly for the
browser. It is made by **Ameyanagi and ReShiki contributors**, who develop
and maintain it. mepd did not write any of it.

- Website: [reshiki.com](https://reshiki.com)
- Source: [github.com/Ameyanagi/ReShiki](https://github.com/Ameyanagi/ReShiki)
- Package: `@ameyanagi/reshiki` on npm, version 0.17.1

mepd embeds their editor unchanged. The bar at the top of the Draw page is
mepd's (the credit and **Send to**); everything under it, from the ReShiki
logo and menus to the canvas and the status bar, is ReShiki's own.
Questions about the editor itself belong on
[ReShiki's issue tracker](https://github.com/Ameyanagi/ReShiki/issues).

## Drawing a reaction

1. Draw the reactants, an arrow, then the products. ReShiki's arrow tool
   is in the tool palette on the left.
2. Tell ReShiki which molecules the arrow joins. A drawn arrow is only a
   picture until it has reaction roles. Select the arrow, choose
   **Reaction roles…** in the panel on the right, then select each
   reactant on the canvas and press **Assign selected molecules** under
   **Reactants**, and the same for the products.

Charges, radicals, E/Z double bonds and tetrahedral stereo carry over.
Several molecules on a side, such as a reagent and two waters, stay
separate molecules.

The drawing stays in the editor while you use the other tools, and in your
browser across reloads.

## Send to

Each destination is available only when the drawing fits it; a disabled one
says why under its button.

- **Reaction channels** takes exactly one reaction and puts it, as reaction
  SMILES, in the first step (**What reacts?**), where it is checked as a
  typed one is (same atoms on both sides, same charge, a possible spin).
  Atom maps drawn in ReShiki are removed, since mepd maps atoms itself,
  comparing the mappings a reaction allows.
- **Nanoreactor** puts every drawn molecule in the box. Identical
  molecules become one species with a count (two waters are `2 O`). Set
  the spin and conditions there as usual.
- **Reaction networks** grows a network from the molecules your scheme
  starts from, the reactants that no drawn reaction makes. They fill
  **Grow one from a molecule** (several become one complex), and you start
  the run. The drawn reactions are listed on that page for you to compare
  with what the run finds. They are not given to the run: a network
  expansion finds its own steps and cannot yet take reactions to search.

## Where the editor comes from

ReShiki's editor is a 24 MB package. mepd does not ship it in its Python
package; the server gets it once:

- The Docker image already holds it (`/opt/reshiki/0.17.1`).
- Elsewhere, opening **Draw** the first time downloads the pinned package
  from the npm registry (the page says so while it does), checks it against
  its published SHA-512 checksum, and keeps it in mepd's data folder next to
  g-xTB. `mepd reshiki setup` does the same ahead of time.
- The public demo never downloads it while running. Without a copy there,
  the Draw page says the editor is not installed.

mepd serves the files from its own address, and the editor fetches nothing
from any other site. The browser downloads about 12 MB (compressed) the
first time the editor opens and keeps it afterwards. The editor needs a tool
area of at least 1040 × 680 pixels, the smallest it is made for; on a
smaller window the page says so.

ReShiki keeps its own settings and recovery drafts in your browser's
storage for mepd's site, as described in its documentation.

## Licence

ReShiki's original code is licensed, at your option, under the MIT License
or the Apache License 2.0 (`MIT OR Apache-2.0`), copyright Ameyanagi and
ReShiki contributors. Third-party material inside it keeps its own
licences. mepd serves ReShiki's licence texts with the editor:

- [LICENSE](/vendor/reshiki/0.17.1/dist/licenses/LICENSE)
- [LICENSE-MIT](/vendor/reshiki/0.17.1/dist/licenses/LICENSE-MIT)
- [LICENSE-APACHE](/vendor/reshiki/0.17.1/dist/licenses/LICENSE-APACHE)
- [NOTICE](/vendor/reshiki/0.17.1/dist/licenses/NOTICE)
- [THIRD-PARTY-NOTICES.txt](/vendor/reshiki/0.17.1/dist/licenses/THIRD-PARTY-NOTICES.txt)

If ReShiki drew structures or schemes in your work, ReShiki suggests this
acknowledgement:

> Chemical structures and reaction schemes were drawn using ReShiki
> (https://reshiki.com/).

## Limits and possible improvements

- Reaction networks grows from the drawing's starting molecules only.
  Searching each drawn reaction as a pair inside a network expansion needs
  the expansion to accept given pairs.
- Drawn atom maps are always removed. An option to keep them, for a
  reaction whose mapping you already know, is possible.
- When the drawing holds a reaction, the Nanoreactor gets every drawn
  molecule, products included.
- The editor is for desktop browsers.
