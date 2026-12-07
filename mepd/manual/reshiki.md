# Drawing with ReShiki

**Draw**, by the reaction box of Reaction channels, opens ReShiki, a free
chemical drawing editor made by Ameyanagi and ReShiki contributors. You draw
the reaction there, and mepd takes it as the reaction SMILES for the search.

## What ReShiki is

ReShiki is a chemical structure and reaction-scheme editor in the style of a
desktop drawing program, written in Rust and compiled to WebAssembly for the
browser. It is made by **Ameyanagi and ReShiki contributors**, who develop
and maintain it. mepd did not write any of it.

- Website: [reshiki.com](https://reshiki.com)
- Source: [github.com/Ameyanagi/ReShiki](https://github.com/Ameyanagi/ReShiki)
- Package: `@ameyanagi/reshiki` on npm, version 0.17.1

mepd embeds their editor unchanged. The panel's top bar is mepd's (the
credit, **Cancel** and **Use drawing**); everything under it, from the
ReShiki logo and menus to the canvas and the status bar, is ReShiki's own.
Questions about the editor itself belong on
[ReShiki's issue tracker](https://github.com/Ameyanagi/ReShiki/issues).

## Drawing a reaction for Reaction channels

1. On the first step (**What reacts?**), click **Draw**. The current
   reaction opens in the editor, so you can start from it or clear it.
2. Draw the reactants, an arrow, then the products. ReShiki's arrow tool
   is in the tool palette on the left.
3. Tell ReShiki which molecules the arrow joins. A drawn arrow is only a
   picture until it has reaction roles. Select the arrow, choose
   **Reaction roles…** in the panel on the right, then select each
   reactant on the canvas and press **Assign selected molecules** under
   **Reactants**, and the same for the products. A reaction that came from
   the box already has its roles.
4. Click **Use drawing**. The reaction box now holds the drawn reaction as
   reaction SMILES, and the page checks it as it checks a typed one (same
   atoms on both sides, same charge, a possible spin).

Charges, radicals, E/Z double bonds and tetrahedral stereo carry over.
Several molecules on a side, such as a reagent and two waters, stay
separate molecules.

**Use drawing** takes exactly one reaction. A drawing with no arrow, or
with two or more steps, asks you to draw a single reaction; a multistep
scheme belongs to a reaction network, which will take drawings later.

Atom maps drawn in ReShiki are removed. mepd maps atoms itself, comparing
the mappings that a reaction allows, so a drawn map does not replace that
search.

Escape, **Cancel** or ✕ closes the editor without changing the reaction box.
Escape works when the focus is in mepd's bar; inside the canvas ReShiki uses
it for its own tools.

## Where the editor comes from

ReShiki's editor is a 24 MB package. mepd does not ship it in its Python
package; the server gets it once:

- The Docker image already holds it (`/opt/reshiki/0.17.1`).
- Elsewhere, the first click on **Draw** downloads the pinned package from
  the npm registry (it says so while it does), checks it against its
  published SHA-512 checksum, and keeps it in mepd's data folder next to
  g-xTB. `mepd reshiki setup` does the same ahead of time.
- The public demo never downloads it while running. Without a copy there,
  **Draw** does not appear.

mepd serves the files from its own address, and the editor fetches nothing
from any other site. The
browser downloads about 12 MB (compressed) the first time the editor opens
and keeps it afterwards. Draw appears only in a window of at least
1040 × 680 pixels, the smallest the editor is made for; it is not offered on
phones.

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

- Only Reaction channels has **Draw** so far. The Nanoreactor's species and
  reaction networks (several steps, from ReShiki's own scheme format) are
  next.
- Drawn atom maps are always removed. An option to keep them, for a
  reaction whose mapping you already know, is possible.
- The editor is for desktop browsers; on a smaller window **Draw** is hidden.
