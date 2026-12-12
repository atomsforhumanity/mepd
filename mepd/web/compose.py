"""Compose a reaction from species already in the workspace (Analyze ›
New reaction).

The reactants (shuttles included: a species on both sides) are placed side
by side as one reaction complex. With products given, those are placed the
same way; the TS search maps the atoms itself. Without products, the bond
rules of the network expansion propose what the complex can become (break
and form up to n bonds, valid Lewis structures), each with a 3D guess in the
complex's own atom order; the ones picked become reactions. Either way the
reaction is an ordinary workspace reaction: hidden complex structures joined
by an edge, so "Find TS" runs on it like on a nanoreactor reaction.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Optional

import numpy as np
from qcref.constants import ANGSTROM_TO_BOHR

from mepd.web import chem
from mepd.web.workspace import Workspace, WorkspaceError, is_species, new_id


def place(structures: list, seed: int = 0):
    """One structure holding every molecule, packed (random orientations in
    a small sphere; mepd.complexes has the other ways of building a complex)."""
    from mepd.complexes import packed

    return packed(structures, seed=seed)


def _elements(structures) -> Counter:
    c = Counter()
    for s in structures:
        c.update(s.symbols)
    return c


def species_structures(ws: Workspace, sids: list[str]) -> list:
    out = []
    for sid in sids:
        rec = ws.structure(sid)
        if not is_species(rec):
            raise WorkspaceError(f"{rec['name']} is not a molecule (a {rec['role']})")
        out.append(ws.load_structure(sid))
    return out


def propose(ws: Workspace, reactants: list[str], *, n_break: int = 2, n_form: int = 2,
            max_products: int = 40) -> dict:
    """What the reactants' complex can become by the bond rules: product
    guesses in the complex's atom order, fewest bond changes first."""
    from mepd.discovery.generators import propose as propose_products
    from mepd.discovery.network_expansion import _perceived_edges, embed_product

    if not reactants:
        raise WorkspaceError("pick at least one reactant")
    rc = place(species_structures(ws, reactants))
    symbols = list(rc.symbols)
    coords = np.asarray(rc.geometry).reshape(-1, 3) / ANGSTROM_TO_BOHR
    edges = _perceived_edges(symbols, coords)
    props, _ = propose_products(
        "bond-rules", symbols, coords, edges, charge=int(rc.charge), multiplicity=int(rc.multiplicity),
        n_break=n_break, n_form=n_form, form_distance=4.5, max_products=max_products, allow_radicals=False,
        allow_zwitterions=False, source=0)
    names = Counter(chem.canonical_key(ws.structure(s)["smiles"] or "") for s in reactants)
    snap = ws.snapshot()
    have = {}   # canonical key -> a species already in the graph (marks a product as known)
    for sid, rec in snap["structures"].items():
        if is_species(rec) and not rec.get("qmmm") and rec.get("smiles"):
            have.setdefault(chem.canonical_key(rec["smiles"]), sid)
    made = {tuple(sorted(r["products"])): rid for rid, r in (snap.get("reactions") or {}).items()
            if sorted(r["reactants"]) == sorted(reactants)}   # these reactants' reactions so far
    out = []
    for p in props:
        frags = sorted(p.smiles.split("."))
        if Counter(chem.canonical_key(f) for f in frags) == names:
            continue   # the same molecules again (a degenerate exchange)
        guess = embed_product(symbols, coords, (edges - set(p.broken)) | set(p.formed))
        s = rc.model_copy(update={"geometry": np.asarray(guess) * ANGSTROM_TO_BOHR})
        known = [have.get(chem.canonical_key(f)) for f in frags]
        out.append({"smiles": p.smiles, "fragments": frags, "known": known,
                    "reaction": made.get(tuple(sorted(known))) if all(known) else None,
                    "broken": [list(b) for b in p.broken],
                    "formed": [list(f) for f in p.formed], "xyz": s.to_xyz()})
    return {"complex_xyz": rc.to_xyz(), "charge": int(rc.charge), "multiplicity": int(rc.multiplicity),
            "proposals": out}


def _fragments(structure) -> list:
    """The molecules of a structure (connected components) as Structures,
    each with the charge and spin of its Lewis structure (summing to the
    structure's charge)."""
    from qcdata import Structure

    from mepd.discovery.nanoreactor import Labeler, components, perceive_bonds

    symbols = list(structure.symbols)
    coords = np.asarray(structure.geometry).reshape(-1, 3) / ANGSTROM_TO_BOHR
    bonds = perceive_bonds(symbols, coords)
    mols = components(len(symbols), bonds)
    labeler = Labeler(symbols, max_charge=max(1, abs(int(structure.charge))))
    labels = labeler.assign(mols, bonds, int(structure.charge))
    # Without charges the labeler prefers neutral molecules, radicals if need
    # be (homolysis): a closed-shell ion pair would come out as two radicals.
    # Then GFN2-xTB's partial charges decide, as in the nanoreactor.
    if len(mols) > 1 and int(structure.multiplicity) == 1 and any(lab.multiplicity > 1 for lab in labels):
        hint = _partial_charges(symbols, coords, int(structure.charge))
        if hint is not None:
            labels = labeler.assign(mols, bonds, int(structure.charge), hint)
    return [Structure(symbols=[symbols[a] for a in comp], geometry=coords[list(comp)] * ANGSTROM_TO_BOHR,
                      charge=lab.charge, multiplicity=lab.multiplicity) for comp, lab in zip(mols, labels)]


def _partial_charges(symbols, coords_angstrom, charge: int):
    """GFN2-xTB atomic partial charges, or None (no xtb here, or it failed)."""
    import tempfile
    from pathlib import Path

    from mepd import programs
    from mepd.discovery.nanoreactor import frame_partial_charges

    exe = programs.xtb_executable(download=False)
    if not exe:
        return None
    with tempfile.TemporaryDirectory(prefix="mepd-charges-") as tmp:
        return frame_partial_charges(symbols, coords_angstrom, charge=charge, multiplicity=1, method="gfn2",
                                     electronic_temperature=300.0, workdir=Path(tmp), executable=exe)


# Small molecules a reaction commonly gives off or takes up: what an unbalanced pair is completed with.
# [name, SMILES, atoms]; tried in this order, so water before hydrogen.
BALANCERS = [
    ("Water", "O", {"H": 2, "O": 1}), ("Hydrogen", "[H][H]", {"H": 2}), ("Hydrogen chloride", "Cl", {"H": 1, "Cl": 1}),
    ("Hydrogen bromide", "Br", {"H": 1, "Br": 1}), ("Carbon dioxide", "O=C=O", {"C": 1, "O": 2}),
    ("Ammonia", "N", {"N": 1, "H": 3}), ("Methanol", "CO", {"C": 1, "H": 4, "O": 1}), ("Nitrogen", "N#N", {"N": 2}),
    ("Carbon monoxide", "[C-]#[O+]", {"C": 1, "O": 1}), ("Hydrogen fluoride", "F", {"H": 1, "F": 1}),
    ("Oxygen", "O=O", {"O": 2}),
]


def balance_atoms(reactants: list[tuple], products: list[tuple], *, most: int = 4, limit: int = 20000) -> Optional[dict]:
    """Balance a reaction. Each side is [(key, atoms: {element: n}, charge, at least)], one entry per molecule
    kind. Returns {"reactants": {key: n}, "products": {key: n}, "add": [(side, balancer index, n)]}: the fewest
    molecules with every count at least what was given and at most `most` more, completed with one of BALANCERS
    on one side when the kinds given cannot balance alone; None when neither works."""
    from itertools import product as every

    kinds = [("R", *r) for r in reactants] + [("P", *p) for p in products]
    if not reactants or not products:
        return None
    spans = [range(int(k[4]), int(k[4]) + most) for k in kinds]
    size = 1
    for sp in spans:
        size *= len(sp)
    if size > limit:      # many kinds: only the counts given, and a balancer
        spans = [range(int(k[4]), int(k[4]) + 1) for k in kinds]
    best = None
    for counts in every(*spans):
        d: Counter = Counter()
        q = 0
        for (side, _key, atoms, charge, _n), n in zip(kinds, counts):
            sign = n if side == "R" else -n
            for el, m in atoms.items():
                d[el] += sign * m
            q += sign * int(charge)
        if q:
            continue
        d = {el: m for el, m in d.items() if m}
        add = []
        if d:
            for bi, (_name, _smi, atoms) in enumerate(BALANCERS):
                for n in range(1, most + 1):
                    if d == {el: n * m for el, m in atoms.items()}:
                        add = [("P", bi, n)]      # atoms left over on the reactants' side: given off
                    elif d == {el: -n * m for el, m in atoms.items()}:
                        add = [("R", bi, n)]
                    if add:
                        break
                if add:
                    break
            if not add:
                continue
        cost = (len(add), sum(counts) + sum(n for _s, _b, n in add), add[0][1] if add else -1)      # the molecules given first: a balancer only when they cannot
        if best is None or cost < best[0]:
            best = (cost, counts, add)
    if best is None:
        return None
    _cost, counts, add = best
    out: dict = {"reactants": {}, "products": {}, "add": add}
    for (side, key, *_rest), n in zip(kinds, counts):
        out["reactants" if side == "R" else "products"][key] = n
    return out


def balance(ws: Workspace, reactants: list[str], products: list[str]) -> dict:
    """What `reactants` -> `products` (structure ids, a molecule taken twice listed twice) needs to balance:
    {"ok", "changed", "reactants": {id: n}, "products": {id: n}, "add": [{"side", "name", "smiles", "n"}]}."""
    def side(ids):
        n = Counter(ids)
        return [(sid, dict(_elements([s])), int(s.charge), n[sid]) for sid, s in zip(n, species_structures(ws, list(n)))]

    found = balance_atoms(side(reactants), side(products))
    if found is None:
        return {"ok": False, "changed": False, "reactants": dict(Counter(reactants)), "products": dict(Counter(products)), "add": []}
    add = [{"side": s, "name": BALANCERS[b][0], "smiles": BALANCERS[b][1], "n": n} for s, b, n in found["add"]]
    changed = bool(add) or found["reactants"] != dict(Counter(reactants)) or found["products"] != dict(Counter(products))
    return {"ok": True, "changed": changed, "reactants": found["reactants"], "products": found["products"], "add": add}


def compose(ws: Workspace, reactants: list[str], *, products: Optional[list[str]] = None,
            proposal: Optional[dict] = None, level: Optional[dict] = None) -> dict:
    """A new workspace reaction. Returns {"reaction", "optimize": structure
    ids to minimize (the complexes, and product species new to the graph)}."""
    from mepd.web.nanoreactor import _label_of

    rs = species_structures(ws, reactants)
    to_optimize = []
    if proposal is not None:
        (rc,) = chem.structures_from_xyz_text(proposal["complex_xyz"], proposal.get("charge"),
                                             proposal.get("multiplicity"))
        (pc,) = chem.structures_from_xyz_text(proposal["xyz"], rc.charge, rc.multiplicity)
        products = []
        for frag in _fragments(pc):
            res = ws.add_or_merge(frag, optimized=False, origin={"kind": "composed", "label": "proposed product"})
            products.append(res["rec"]["id"])
            if not res["merged"]:
                to_optimize.append(res["rec"]["id"])
    elif products:
        ps = species_structures(ws, products)
        if _elements(rs) != _elements(ps):
            raise WorkspaceError("the atoms do not balance: add the missing species (e.g. a shuttle on both "
                                 "sides, or a second product)")
        if sum(int(s.charge) for s in rs) != sum(int(s.charge) for s in ps):
            raise WorkspaceError("the charges do not balance")
        rc, pc = place(rs), place(ps)
    else:
        raise WorkspaceError("give the products, or pick one of the proposals")
    names = {sid: ws.structure(sid)["name"] for sid in [*reactants, *products]}
    label = _label_of(reactants, products, names)
    key = new_id("c_")
    sids = []
    for side, s in (("reactant", rc), ("product", pc)):
        rec = ws.add_structure(s, name=f"{label} [{side}s]", smiles=chem.perceive_smiles(s), optimized=False,
                               role="complex", merge=False,
                               origin={"kind": "composed", "label": f"composed {side}s"})
        sids.append(rec["id"])
        to_optimize.append(rec["id"])
    edge = ws.add_edge(sids[0], sids[1], reaction=False, origin={"kind": "composed", "proposed": True,
                                                 "headline": "composed reaction: run a TS search on it"})
    rec = ws.put_reaction(reactants=list(reactants), products=list(products),
                          origin={"kind": "composed", "job": None, "index": key}, label=label, count=0,
                          reverse_count=0, delta_e_kcal=None, complexes=sids, edge=edge["id"], events=[],
                          composed=time.time())
    return {"reaction": rec, "optimize": to_optimize}


def complex_members(ws: Workspace, counts: dict) -> list:
    """{species id: how many} -> the complex's members (sorted, repeated)."""
    members = sorted(sid for sid, n in counts.items() for _ in range(int(n)))
    if len(members) < 2:
        raise WorkspaceError("a complex needs at least two molecules")
    if len(members) > 12:
        raise WorkspaceError("at most 12 molecules in one complex")
    species_structures(ws, list(dict.fromkeys(members)))   # all molecules (not TSs or complexes)
    return members


def make_complex(ws: Workspace, counts: dict, method: str = "packed") -> dict:
    """A complex of species in the graph, `counts` {species id: how many},
    built at once by "packed" (random orientations in the smallest sphere:
    each call another arrangement, a new geometry of the complex).
    Minimizing gathers them. Returns {"complex", "existing"}."""
    from mepd.complexes import build

    members = complex_members(ws, counts)
    have = [rec for rec in ws.snapshot()["structures"].values()
            if rec.get("role") == "complex" and sorted(rec.get("members") or []) == members]
    (s,) = build(species_structures(ws, members), method, seed=len(have))
    res = ws.add_or_merge(s, optimized=False, origin={"kind": "composed", "label": f"complex built from species ({method})"})
    if res["rec"].get("role") != "complex":
        raise WorkspaceError("these molecules bonded when placed together: no complex of them")
    return {"complex": res["rec"], "existing": res["duplicate"]}


def complex_intact(ws: Workspace, sid: str) -> Optional[bool]:
    """Whether a built complex's geometry holds exactly its molecules (none
    reacted, none drifted off as a bond change would show)."""
    rec = ws.structure(sid)
    if not rec.get("members"):
        return None
    want = Counter(chem.canonical_key(ws.structure(m).get("smiles") or "") for m in rec["members"])
    got = Counter(chem.canonical_key(chem.perceive_smiles(f) or "") for f in _fragments(ws.load_structure(sid)))
    return want == got


def reaction_from_endpoints(ws: Workspace, start, end, *, origin: dict, energies=(None, None),
                            level: Optional[dict] = None, label: str = "", ts: Optional[dict] = None) -> Optional[dict]:
    """Two endpoint geometries (same atoms, same order) as a reaction in the
    uniform model -- if either holds more than one molecule: each end split
    into its molecules (species nodes, merged with known ones), the exact
    endpoint geometries kept as the reaction's two complexes, joined by the
    reaction edge (where TS searches run). `ts` ({job, entry, barrier_kcal})
    puts a TS already found on that edge. Returns None for a one-molecule to
    one-molecule reaction (a plain edge between the two species is that
    reaction already)."""
    from mepd.web.nanoreactor import _label_of

    sides = [_fragments(start), _fragments(end)]
    if len(sides[0]) < 2 and len(sides[1]) < 2:
        return None
    ids, added = [], []
    for frags in sides:
        side = []
        for f in frags:
            res = ws.add_or_merge(f, optimized=False, origin={**origin, "label": f"{origin.get('label', 'reaction')} (molecule)"})
            added.append(res)
            side.append(res["rec"]["id"])
        ids.append(side)
    if sorted(ids[0]) == sorted(ids[1]):
        raise WorkspaceError("both sides are the same molecules, so there is no reaction to search")
    # The same reaction (same molecules on each side) already in Explore: reuse it.
    snap = ws.snapshot()
    for r in (snap.get("reactions") or {}).values():
        if sorted(r["reactants"]) == sorted(ids[0]) and sorted(r["products"]) == sorted(ids[1]) \
                and r.get("edge") in snap["edges"]:
            return {"reaction": r, "edge": r["edge"], "species": ids, "added": added, "existing": True}
    names = {sid: ws.structure(sid)["name"] for sid in ids[0] + ids[1]}
    text = label or _label_of(ids[0], ids[1], names)
    cx = []
    for side, s, e in (("reactant", start, energies[0]), ("product", end, energies[1])):
        cx.append(ws.add_structure(s, name=f"{text} [{side}s]", smiles=chem.perceive_smiles(s), energy=e,
                                   optimized=e is not None, level=level if e is not None else None, role="complex",
                                   merge=False, origin={**origin, "label": f"{origin.get('label', 'reaction')} {side}s"})["id"])
    edge_origin = {**origin, "proposed": ts is None, "headline": "run a TS search on this reaction"}
    if ts is not None:
        edge_origin = {"kind": "job", "job": ts.get("job"), "entry": ts.get("entry"), "group": "irc", "has_ts": True,
                       "barrier_kcal": ts.get("barrier_kcal"), "headline": "TS + IRC from Design"}
    edge = ws.add_edge(cx[0], cx[1], reaction=False, origin=edge_origin)
    rec = ws.put_reaction(reactants=ids[0], products=ids[1], origin={**origin, "job": None, "index": new_id("d_")},
                          label=text, count=0, reverse_count=0, delta_e_kcal=None, complexes=cx, edge=edge["id"],
                          events=[])
    return {"reaction": rec, "edge": edge["id"], "species": ids, "added": added}
