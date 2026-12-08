"""Reaction network expansion: propose products of a structure by graph
rules instead of Hessian sampling, optimize them, and repeat from the new
species.

The built-in generator ("bond-rules") applies every combination of up to
`n_break` bond breaks and `n_form` bond formations to the molecular graph
(formations only between atoms within `form_distance` of each other), keeps
graphs whose atoms stay within normal coordination ranges and that have a
valid Lewis structure for the total charge and spin (RDKit's
DetermineBondOrders), and builds each product's 3D guess from the reactant
geometry by a restrained relaxation onto the new bonds -- so every product
keeps the reactant's atom order and can go straight into a path search.

Methods (see REFERENCES). mepd reimplements published methods; it uses no
code from ZStruct, YARP or Chemoton:
  * the break/form enumeration over the bond graph is based on ZStruct
    (Zimmerman 2013) and on YARP's n-break/n-form ("b2f2") enumeration
    (Zhao & Savoie 2021);
  * the Lewis-structure filter is RDKit's DetermineBondOrders, an
    implementation of xyz2mol (Kim & Kim 2015);
  * flux steering (steer="flux") follows the concentration-flux criterion of
    Bensberg & Reiher (2023) and the rate-based model enlargement of Susnow
    et al. (1997); see mepd.discovery.kinetics;
  * the restrained relaxation that builds each product guess is mepd's own
    heuristic (springs on the product bonds, repulsion elsewhere, a weak
    tether to the source geometry), not a published method;
  * the live view's animations are geodesic interpolations (Zhu, Thompson &
    Martinez 2019).

Generators are registered in mepd/discovery/generators.py ("bond-rules" is
the built-in one); any other plugs in by import path: a callable
`generate(structure, **options)` returning product Structures in the same
atom order (or xyz paths). `products_file` imports products an external
tool (autodE, Chemoton, ...) already wrote, as a multi-frame xyz in the
reactant's atom order.
"""
from __future__ import annotations

import importlib
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np
from qcref.constants import ANGSTROM_TO_BOHR, HARTREE_TO_KCAL_PER_MOL

from mepd.nodes.node import StructureNode
from mepd.nodes.nodehelpers import _connectivity_matches

OnEvent = Optional[Callable[[str, dict], None]]

# What each stage is, and where it comes from (written into summary.json and
# shown by the CLI and the web UI).
REFERENCES = {
    "enumeration": {
        "method": "break up to n bonds and form up to m bonds on the molecular graph: mepd's reimplementation of "
                  "the enumeration of ZStruct and of YARP's b2f2 scheme (based on their published methods; no code "
                  "from either is used)",
        "cite": ["P. M. Zimmerman, J. Comput. Chem. 34, 1385-1392 (2013), doi:10.1002/jcc.23271",
                 "Q. Zhao, B. M. Savoie, Nat. Comput. Sci. 1, 479-490 (2021), doi:10.1038/s43588-021-00101-3"],
    },
    "lewis_filter": {
        "method": "bond orders and formal charges from connectivity: RDKit DetermineBondOrders (xyz2mol)",
        "cite": ["Y. Kim, W. Y. Kim, Bull. Korean Chem. Soc. 36, 1769-1777 (2015), doi:10.1002/bkcs.10334"],
    },
    "guess_geometry": {
        "method": "mepd heuristic: restrained relaxation of the source geometry onto the product bonds (not a published method)",
        "cite": [],
    },
    "kinetics": {
        "method": "flux steering: Eyring rates from each verified TS (electronic barriers, lowest conformer of each "
                  "species), first-order microkinetics from the seed, expand species whose concentration flux "
                  "reaches the threshold",
        "cite": ["concentration-flux criterion: M. Bensberg, M. Reiher, Isr. J. Chem. 63, "
                 "e202200123 (2023), doi:10.1002/ijch.202200123",
                 "rate-based model enlargement (RMG): R. G. Susnow, A. M. Dean, W. H. Green, P. Peczak, "
                 "L. J. Broadbelt, J. Phys. Chem. A 101, 3731-3740 (1997), doi:10.1021/jp9637690"],
    },
    "animation": {
        "method": "geodesic interpolation between source and product (live view only)",
        "cite": ["X. Zhu, K. C. Thompson, T. J. Martinez, J. Chem. Phys. 150, 164103 (2019), doi:10.1063/1.5090303"],
    },
}
Edge = tuple[int, int]

# procedure="staged" (docs/network-expansion.md, "The staged procedure"). A structure with no thermal correction
# yet is closed by the access cutoff only when its electronic height above the seed exceeds the cutoff by more
# than this (kcal/mol), provisionally: the summary says so.
PROVISIONAL_MARGIN_KCAL = 15.0
# ... and a higher-level (steering) single point goes only to the deciding window: of each populated species, the
# IRC-verified open steps whose free barrier (explorer level) lies within RT ln 100 + this of the lowest one out
# of it. Source: recorded benchmark runs (a 4.78 kcal/mol margin kept 78 % of the TSs the steering
# level keeps in the worst system; 6 is that, rounded up).
LEVEL_MARGIN_KCAL = 6.0
# what a staged gate compared (summary.json: closed.energy_used, not_searched.energy_used)
GATE_ENERGY = {
    "free": "free, explorer level: electronic energy + thermal correction, above the seed's",
    "electronic": "electronic, explorer level, above the seed (no thermal correction yet): against the cutoff + "
                  f"{PROVISIONAL_MARGIN_KCAL:g} kcal/mol",
}

# (min, max) number of bonded neighbours an atom may have in a proposed
# product (neutral atoms; a charged system widens these by one).
COORDINATION = {
    "H": (1, 1), "B": (2, 4), "C": (1, 4), "N": (1, 4), "O": (1, 2), "F": (0, 1),
    "Si": (2, 4), "P": (1, 5), "S": (1, 4), "Cl": (0, 1), "Se": (1, 2), "Br": (0, 1), "I": (0, 1),
}


def _emit(on_event: OnEvent, event: str, **payload) -> None:
    if on_event is not None:
        on_event(event, payload)


def _now() -> float:
    """The wall time of a record (epoch seconds, as the event log's "t")."""
    import time

    return round(time.time(), 2)


def _rec(step) -> dict:
    """A step's record (kinetics.Step.rec: recording only); a step saved before steps had one gets it."""
    return step.__dict__.setdefault("rec", {})


def _edge(i: int, j: int) -> Edge:
    return (i, j) if i < j else (j, i)


def graph_edges(node: StructureNode) -> set[Edge]:
    return {_edge(int(i), int(j)) for i, j in node.graph.edges}


@dataclass
class Proposal:
    """One proposed product of `source`: the bonds it breaks and forms."""
    source: int
    broken: tuple[Edge, ...]
    formed: tuple[Edge, ...]
    smiles: str
    structure: object = None  # guess geometry (qcdata Structure), reactant atom order
    frames: Optional[list] = field(default=None, repr=False)  # live view: source-to-guess animation
    key: Optional[str] = None  # recording only: a structures generator's product as it meant it (its stereo SMILES)

    @property
    def label(self) -> str:
        parts = [f"-{i}-{j}" for i, j in self.broken] + [f"+{i}-{j}" for i, j in self.formed]
        return " ".join(parts) or "external"


# Metals (and the charges they usually carry as ions, most common first). A
# metal is kept out of the Lewis-structure check -- xyz2mol only handles
# main-group bonding -- as an ion of one of these charges whose bonds to
# ligands are coordination (dative) bonds; the rest must still have a Lewis
# structure with the remaining charge.
METAL_CHARGES = {
    "Li": (1,), "Na": (1,), "K": (1,), "Rb": (1,), "Cs": (1,),
    "Be": (2,), "Mg": (2,), "Ca": (2,), "Sr": (2,), "Ba": (2,),
    "Al": (3,), "Ga": (3,), "In": (3,), "Tl": (1, 3), "Sn": (2, 4), "Pb": (2, 4),
    "Sc": (3,), "Ti": (4, 3, 2), "V": (3, 2, 4), "Cr": (3, 2), "Mn": (2, 3), "Fe": (2, 3), "Co": (2, 3),
    "Ni": (2, 0), "Cu": (1, 2), "Zn": (2,), "Y": (3,), "Zr": (4,), "Mo": (0, 2, 3), "Ru": (2, 3),
    "Rh": (1, 3), "Pd": (0, 2), "Ag": (1,), "Cd": (2,), "Hf": (4,), "W": (0, 6), "Re": (1, 3), "Os": (2,),
    "Ir": (1, 3), "Pt": (0, 2), "Au": (1, 3), "Hg": (2, 1), "La": (3,), "Ce": (3, 4),
}


def _lewis_mol(symbols, edges, charge, multiplicity, *, allow_radicals, allow_zwitterions):
    """The graph with bond orders and formal charges (xyz2mol) if it has a
    Lewis structure with the given total charge and spin; None otherwise."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.RWMol()
    for s in symbols:
        atom = Chem.Atom(s)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j in edges:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    mol.AddConformer(Chem.Conformer(len(symbols)))
    mol = mol.GetMol()
    if not symbols:
        return mol if charge == 0 else None
    try:
        rdDetermineBonds.DetermineBondOrders(mol, charge=int(charge), allowChargedFragments=True)
    except Exception:
        return None
    if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != charge:
        return None
    n_charged = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() != 0)
    if n_charged > abs(charge) + (2 if allow_zwitterions else 0):
        return None
    radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    if not allow_radicals and radicals != multiplicity - 1:
        return None
    return mol


def _display_smiles(structure) -> Optional[str]:
    """A SMILES to draw `structure` by, when its Lewis SMILES could not be
    assigned (hypervalent atoms, unusual bonding): connectivity-perceived,
    as the web library does (RDKit, then Open Babel). None if neither can."""
    import qcinf

    for backend in ("rdkit", "openbabel"):
        try:
            return qcinf.structure_to_smiles(structure, backend=backend)
        except Exception:
            continue
    return None


def _smiles(mol) -> str:
    from rdkit import Chem

    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol, sanitize=False))
    except Exception:
        return Chem.MolToSmiles(mol)


_DONORS = {"N", "O", "F", "P", "S", "Cl", "Se", "Br", "I", "As", "Te"}
_TRANSITION = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Y", "Zr", "Mo", "Ru", "Rh", "Pd", "Ag",
               "Cd", "Hf", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}


def _can_coordinate(atom, metal: str) -> bool:
    """A ligand atom that can bind a metal: a lone-pair donor (heteroatom or
    anion), or -- for transition metals -- a carbon of a pi bond."""
    if atom.GetFormalCharge() < 0:
        return True
    if atom.GetSymbol() in _DONORS:
        return True
    if metal in _TRANSITION and atom.GetSymbol() == "C":
        return any(b.GetBondType() in (b.GetBondType().DOUBLE, b.GetBondType().TRIPLE, b.GetBondType().AROMATIC)
                   for b in atom.GetBonds())
    return False


def lewis_smiles(symbols: Sequence[str], edges: Iterable[Edge], charge: int = 0, multiplicity: int = 1,
                 *, allow_radicals: bool = False, allow_zwitterions: bool = False) -> Optional[str]:
    """Canonical SMILES of the graph if it has a Lewis structure with the
    given total charge (and, unless `allow_radicals`, exactly
    `multiplicity - 1` unpaired electrons); None otherwise. Metal atoms (see
    METAL_CHARGES) are ions bound to their ligands by dative bonds, so a
    metal's binding site is part of the species (free Mg2+ and Mg2+ on a
    carbonyl O are different species)."""
    import itertools

    from rdkit import Chem

    symbols = list(symbols)
    edges = [(int(i), int(j)) for i, j in edges]
    metals = [k for k, s in enumerate(symbols) if s in METAL_CHARGES]
    if not metals:
        mol = _lewis_mol(symbols, edges, charge, multiplicity,
                         allow_radicals=allow_radicals, allow_zwitterions=allow_zwitterions)
        return _smiles(mol) if mol is not None else None
    organic = [k for k in range(len(symbols)) if k not in metals]
    where = {k: n for n, k in enumerate(organic)}
    org_edges = [(where[i], where[j]) for i, j in edges if i in where and j in where]
    ligand_bonds = [(i, j) if i in where else (j, i) for i, j in edges if (i in where) != (j in where)]
    if any(i in metals and j in metals for i, j in edges):
        return None   # metal-metal bonds: beyond this simple ionic picture
    # Coordination does not count against a ligand atom's valence here: it
    # donates a lone pair. Try the metals' usual charges, most common first.
    for charges in itertools.islice(itertools.product(*(METAL_CHARGES[symbols[k]] for k in metals)), 64):
        mol = _lewis_mol([symbols[k] for k in organic], org_edges, charge - sum(charges), multiplicity,
                         allow_radicals=allow_radicals, allow_zwitterions=True if allow_zwitterions else False)
        if mol is None:
            continue
        if not all(_can_coordinate(mol.GetAtomWithIdx(where[lig]), symbols[metal]) for lig, metal in ligand_bonds):
            return None   # e.g. a metal "bound" to a C-H hydrogen or an sp3 carbon: not a coordination bond
        rw = Chem.RWMol(mol)
        index = {}
        for k, q in zip(metals, charges):
            atom = Chem.Atom(symbols[k])
            atom.SetFormalCharge(int(q))
            atom.SetNoImplicit(True)
            index[k] = rw.AddAtom(atom)
        for lig, metal in ligand_bonds:
            rw.AddBond(where[lig], index[metal], Chem.BondType.DATIVE)
        try:
            return _smiles(rw.GetMol())
        except Exception:
            continue
    return None


def _coordination_ok(symbols, degree, charged: bool) -> bool:
    for s, d in zip(symbols, degree):
        lo, hi = COORDINATION.get(s, (0, 6))
        if d < lo - charged or d > hi + charged:
            return False
    return True


def enumerate_bond_changes(
    symbols: Sequence[str], coords_angstrom: np.ndarray, edges: set[Edge], *,
    charge: int = 0, multiplicity: int = 1, n_break: int = 2, n_form: int = 2,
    form_distance: float = 4.0, max_products: int = 50, max_combinations: int = 500_000,
    allow_radicals: bool = False, allow_zwitterions: bool = False, source: int = 0,
    exclude_smiles: Iterable[str] = (),
) -> tuple[list[Proposal], dict]:
    """Every distinct product species reachable by <= n_break breaks and
    <= n_form formations, fewest changes first (then the closest formed
    atoms), at most `max_products`. Also returns counts for reporting."""
    n = len(symbols)
    coords = np.asarray(coords_angstrom, dtype=float)
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    bonds = sorted(edges)
    formable = sorted(_edge(i, j) for i in range(n) for j in range(i + 1, n)
                      if (i, j) not in edges and dist[i, j] <= form_distance)
    degree0 = np.zeros(n, dtype=int)
    for i, j in bonds:
        degree0[i] += 1
        degree0[j] += 1
    seen = set(exclude_smiles)
    reactant = lewis_smiles(symbols, bonds, charge, multiplicity, allow_radicals=True, allow_zwitterions=True)
    if reactant:
        seen.add(reactant)
    found: list[tuple[tuple, Proposal]] = []
    stats = {"combinations": 0, "lewis_checked": 0, "clipped": False, "formable_pairs": len(formable)}
    for nb, nf in sorted(((b, f) for b in range(n_break + 1) for f in range(n_form + 1) if b + f),
                         key=lambda bf: (sum(bf), bf)):
        for broken in itertools.combinations(bonds, nb):
            deg_b = degree0.copy()
            for i, j in broken:
                deg_b[i] -= 1
                deg_b[j] -= 1
            for formed in itertools.combinations(formable, nf):
                stats["combinations"] += 1
                if stats["combinations"] > max_combinations:
                    stats["clipped"] = True
                    break
                deg = deg_b.copy()
                for i, j in formed:
                    deg[i] += 1
                    deg[j] += 1
                if not _coordination_ok(symbols, deg, charge != 0):
                    continue
                product = (set(bonds) - set(broken)) | set(formed)
                stats["lewis_checked"] += 1
                smi = lewis_smiles(symbols, product, charge, multiplicity,
                                   allow_radicals=allow_radicals, allow_zwitterions=allow_zwitterions)
                if smi is None or smi in seen:
                    continue
                seen.add(smi)
                key = (nb + nf, sum(dist[i, j] for i, j in formed))
                found.append((key, Proposal(source, tuple(broken), tuple(formed), smi)))
            if stats["clipped"]:
                break
        if stats["clipped"]:
            break
    found.sort(key=lambda kp: kp[0])
    stats["distinct_products"] = len(found)
    return [p for _, p in found[:max_products]], stats


def embed_product(symbols: Sequence[str], coords_angstrom: np.ndarray, product_edges: set[Edge],
                  *, tether: float = 0.02, attempts: int = 6, env: Optional[np.ndarray] = None,
                  env_atoms: Optional[int] = None, env_distance: float = 1.8) -> np.ndarray:
    """A guess geometry (Angstrom) for the product graph, starting from the
    reactant's: bonded pairs pulled to covalent length, 1-3 pairs and
    non-bonded pairs pushed out of contact, a weak tether to the start so
    the rest of the molecule stays put. `env`: fixed atoms (a QM/MM
    environment, Angstrom) the first `env_atoms` atoms are kept
    `env_distance` away from."""
    from rdkit import Chem
    from scipy.optimize import minimize

    table = Chem.GetPeriodicTable()
    x0 = np.asarray(coords_angstrom, dtype=float)
    n = len(symbols)
    rcov = np.array([table.GetRcovalent(s) for s in symbols])
    iu, ju = np.triu_indices(n, 1)
    rsum = rcov[iu] + rcov[ju]
    adj = np.zeros((n, n), dtype=bool)
    for i, j in product_edges:
        adj[i, j] = adj[j, i] = True
    one_three = (adj.astype(int) @ adj.astype(int)) > 0
    bonded = adj[iu, ju]
    target = np.where(bonded, rsum, np.where(one_three[iu, ju], 1.5 * rsum, np.minimum(2.2 * rsum, 3.0)))

    def fg(flat):
        x = flat.reshape(n, 3)
        d = x[iu] - x[ju]
        r = np.linalg.norm(d, axis=1) + 1e-12
        dev = r - target
        active = bonded | (dev < 0)  # bonds are springs; everything else only repels
        e = np.sum(dev[active] ** 2) + tether * np.sum((x - x0) ** 2)
        coef = np.where(active, 2 * dev / r, 0.0)[:, None] * d
        g = 2 * tether * (x - x0)
        np.add.at(g, iu, coef)
        np.add.at(g, ju, -coef)
        if env is not None and len(env):
            m = n if env_atoms is None else int(env_atoms)
            de = x[:m, None, :] - env[None, :, :]
            re = np.linalg.norm(de, axis=2) + 1e-12
            short = np.minimum(re - env_distance, 0.0)
            e += np.sum(short ** 2)
            g[:m] += np.sum((2 * short / re)[:, :, None] * de, axis=1)
        return e, g.ravel()

    def relax(start):
        res = minimize(fg, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        return res.x.reshape(n, 3), float(res.fun)

    # Restarts from randomly kicked starts escape symmetric traps (e.g. an H
    # moving along a linear molecule's axis has to go around the atom in
    # between, not through it); the first whose bonds are the product's wins.
    rng = np.random.default_rng(0)
    best = None
    for attempt in range(attempts):
        x, fun = relax(x0 + (0.0 if attempt == 0 else 0.3 * attempt) * rng.standard_normal(x0.shape))
        if _perceived_edges(symbols, x) == set(product_edges):
            return x
        if best is None or fun < best[1]:
            best = (x, fun)
    return best[0]


def build_partners(sources: list, target, run_inputs) -> tuple[list, list]:
    """For each node in `sources`, `target` built in its frame: every atom
    where it is in that node, the target's bonds pulled to length
    (`embed_product`), then minimized with the run's engine. A partner whose
    bonds or stereochemistry come out different from `target`'s is dropped
    with its source. `target` (same atom order as the sources) also gives
    the charge and spin. Returns (kept sources, their partners)."""
    from mepd.nodes.nodehelpers import _is_connectivity_identical

    want = {_edge(int(u), int(v)) for u, v in target.graph.edges()}
    kept, guesses = [], []
    for node in sources:
        try:
            xyz = embed_product(list(node.structure.symbols),
                                np.asarray(node.structure.geometry) / ANGSTROM_TO_BOHR, want)
        except Exception:
            continue
        kept.append(node)
        guesses.append(StructureNode(structure=target.structure.model_copy(
            update={"geometry": np.asarray(xyz) * ANGSTROM_TO_BOHR})))
    keywords = {"coordsys": "cart", "maxit": 500, **(getattr(run_inputs, "geometry_optimizer_kwds", None) or {})}
    batch = getattr(run_inputs.engine, "compute_geometry_optimizations", None)
    if callable(batch):
        try:
            trajectories = batch(guesses, keywords=keywords)
        except TypeError:
            trajectories = batch(guesses)
    else:
        trajectories = [run_inputs.engine.compute_geometry_optimization(g, keywords=keywords) for g in guesses]
    pairs = []
    for src, traj in zip(kept, trajectories):
        if not traj:
            continue
        built = StructureNode(structure=traj[-1].structure)
        if {_edge(int(u), int(v)) for u, v in built.graph.edges()} == want and _is_connectivity_identical(
                built, target, verbose=False, collect_comparison=False):
            pairs.append((src, built))
    return [s for s, _ in pairs], [b for _, b in pairs]


def _perceived_edges(symbols, coords_angstrom) -> set[Edge]:
    """Bonds as mepd perceives them (openbabel, as StructureNode.graph)."""
    from qcdata import Structure

    node = StructureNode(structure=Structure(symbols=list(symbols), geometry=np.asarray(coords_angstrom) * ANGSTROM_TO_BOHR))
    return graph_edges(node)


def _structure_with(structure, coords_angstrom):
    return structure.model_copy(update={"geometry": np.asarray(coords_angstrom) * ANGSTROM_TO_BOHR})


# neighbours of an atom with no multiple bond: a bond between two such atoms has three staggered rotamers
_SATURATED = {"C": 4, "Si": 4, "N": 3, "P": 3, "O": 2, "S": 2}


def ts_rotamer_guesses(ts, ends) -> tuple[list, list[Edge]]:
    """TS guesses for the other rotamers of transition state `ts` (a Structure): the same reacting core, the rest
    turned about one or two of its rotatable bonds. `ends`: the TS's two IRC ends (Structures in its atom order);
    the bonds that differ between them are the core, and a bond is rotatable when both ends have it, it is in no
    ring of the two ends' bonds together (so the core's forming ring stays shut and its distances stay as they
    are), and the side it turns is not a symmetric top (CH3, CF3, NH2). Each bond turns by 180 degrees (120 and
    240 when both its atoms are saturated); each pair of bonds by those first turns together.
    Returns ([(guess Structure, what)], core pairs)."""
    symbols = [str(s) for s in ts.symbols]
    xyz = np.asarray(ts.geometry, dtype=float) / ANGSTROM_TO_BOHR
    e1, e2 = (graph_edges(StructureNode(structure=e)) for e in ends)
    n = len(symbols)
    adj = [set() for _ in range(n)]
    for i, j in e1 | e2:
        adj[i].add(j)
        adj[j].add(i)

    def side(u, v) -> set:
        """The atoms reached from v without crossing the bond u-v."""
        seen, todo = {v}, [v]
        while todo:
            x = todo.pop()
            for y in adj[x] - seen:
                if not (x == v and y == u):
                    seen.add(y)
                    todo.append(y)
        return seen

    bonds = []
    for u, v in sorted(e1 & e2):
        s = side(u, v)
        if u in s:
            continue
        moving, pivot, anchor = (s, v, u) if len(s) <= n - len(s) else (set(range(n)) - s, u, v)
        rest = moving - {pivot}
        if not rest or (len(rest) >= 2 and all(len(adj[a]) == 1 for a in rest) and len({symbols[a] for a in rest}) == 1):
            continue
        saturated = all(len(adj[a]) == _SATURATED.get(symbols[a], -1) for a in (u, v))
        bonds.append((anchor, pivot, sorted(moving), (120.0, 240.0) if saturated else (180.0,)))

    def turn(x, bond, degrees):
        anchor, pivot, moving, _ = bond
        axis = (x[pivot] - x[anchor]) / np.linalg.norm(x[pivot] - x[anchor])
        t, p = np.radians(degrees), x[moving] - x[pivot]
        out = x.copy()
        out[moving] = (p * np.cos(t) + np.cross(axis, p) * np.sin(t) + np.outer(p @ axis, axis) * (1.0 - np.cos(t))
                       + x[pivot])
        return out

    out = [(turn(xyz, b, d), f"{b[0]}-{b[1]} {d:g}") for b in bonds for d in b[3]]
    out += [(turn(turn(xyz, b1, b1[3][0]), b2, b2[3][0]), f"{b1[0]}-{b1[1]} {b1[3][0]:g}, {b2[0]}-{b2[1]} {b2[3][0]:g}")
            for k, b1 in enumerate(bonds) for b2 in bonds[k + 1:]]
    return [(_structure_with(ts, x), what) for x, what in out], sorted(e1 ^ e2)


class _View:
    """What the bond rules see of a structure: the whole molecule, or, for a
    QM/MM system (mepd.qmmm), its QM model -- the QM atoms capped with their
    link hydrogens, at the QM charge and spin. Link hydrogens never take
    part in a bond change; product guesses are built inside the fixed
    environment and put back into the full system."""

    def __init__(self, region=None):
        self.region = region

    def symbols(self, node) -> list:
        return list(self.region.model_symbols) if self.region else list(node.symbols)

    def charge_mult(self, node) -> tuple[int, int]:
        if self.region:
            return int(self.region.qm_charge), int(self.region.qm_multiplicity)
        return int(node.structure.charge), int(node.structure.multiplicity)

    def coords(self, node) -> np.ndarray:
        x = np.asarray(node.coords, dtype=float) / ANGSTROM_TO_BOHR
        return self.region.model_coords(x) if self.region else x

    def edges(self, node) -> set:
        if self.region:
            return _perceived_edges(self.symbols(node), self.coords(node))
        return graph_edges(node)

    def keep(self, props: list) -> list:
        if not self.region:
            return props
        nqm = len(self.region.qm_atoms)
        return [p for p in props if all(i < nqm and j < nqm for i, j in (*p.broken, *p.formed))]

    def environment(self, node) -> Optional[np.ndarray]:
        """Environment atoms near the QM region (Angstrom), without the
        atoms of cut bonds."""
        if not self.region:
            return None
        x = np.asarray(node.coords, dtype=float) / ANGSTROM_TO_BOHR
        skip = set(self.region.qm_atoms) | {m for _, m in self.region.links}
        mm = np.array([i for i in range(len(x)) if i not in skip], dtype=int)
        if not len(mm):
            return None
        d = np.linalg.norm(x[mm][:, None] - x[self.region.qm_atoms][None], axis=2).min(axis=1)
        return x[mm[d < 6.0]]

    def full_structure(self, node, guess) -> object:
        if not self.region:
            return _structure_with(node.structure, guess)
        x = np.asarray(node.coords, dtype=float) / ANGSTROM_TO_BOHR
        x[self.region.qm_atoms] = np.asarray(guess)[:len(self.region.qm_atoms)]
        return _structure_with(node.structure, x)



def nanoreactor_anchors(region) -> list[int]:
    """Atoms of a QM/MM system's QM model (`region.model_structure`) the
    nanoreactor holds in place relative to each other: the link H, which
    stand where the protein's backbone (or the rest of a molecule) was, and
    the QM atoms they cap (CB of a side chain). Held, the side chains of the
    QM region stay arranged as the protein keeps them instead of flying off
    in the hot MD."""
    nqm = len(region.qm_atoms)
    return [nqm + k for k in range(len(region.links))] + sorted({region.qm_atoms.index(q) for q, _ in region.links})


def _kabsch_rmsd_bohr(P: np.ndarray, Q: np.ndarray) -> float:
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    S[-1] *= np.sign(np.linalg.det(U @ Vt))
    return math.sqrt(max(0.0, float(np.sum(P * P) + np.sum(Q * Q) - 2.0 * S.sum()) / len(P)))


def piece_band_deltas(piece_file) -> Optional[tuple]:
    """For a piece a path search left at its depth limit (`.../tree/node_K_deferred_M.xyz`, its two band ends), the
    rise of its parent band (`node_K_rejected.xyz` + `.energies`, the band that split) inside the piece above each end:
    (top - band at the start frame, top - band at the end frame), kcal/mol, or None when it cannot be told. The piece
    is located by matching each end frame to the band image with the smallest Kabsch RMSD (all atoms); it spans the
    images between the two."""
    from mepd.qcdata_structure_helpers import read_multiple_structure_from_file

    try:
        fp = Path(piece_file)
        stem = fp.name.split("_deferred_")[0]
        band_fp = fp.with_name(f"{stem}_rejected.xyz")
        if not band_fp.is_file():
            return None
        band = [np.asarray(f.geometry, dtype=float) for f in read_multiple_structure_from_file(band_fp)]
        energies = np.atleast_1d(np.loadtxt(band_fp.with_suffix(".energies")))
        ends = [np.asarray(f.geometry, dtype=float) for f in read_multiple_structure_from_file(fp)]
    except Exception:
        return None
    if len(ends) < 2 or len(band) < 3 or len(band) != len(energies):
        return None
    i = min(range(len(band)), key=lambda j: _kabsch_rmsd_bohr(ends[0], band[j]))
    j = min(range(len(band)), key=lambda j: _kabsch_rmsd_bohr(ends[-1], band[j]))
    if i == j:
        return None
    lo, hi = min(i, j), max(i, j)
    top = float(energies[lo:hi + 1].max())
    return ((top - float(energies[i])) * HARTREE_TO_KCAL_PER_MOL, (top - float(energies[j])) * HARTREE_TO_KCAL_PER_MOL)


def check_close_rungs(rungs, cutoff_kcal, split_mode: str = "connected") -> list:
    """The closure ladder's rungs (kcal/mol, the cutoff's scale) as used: rising, the cutoff appended when the list
    ends below it. ValueError when they need --split-intermediates connected, do not rise, or one lies above the
    cutoff (species above the cutoff are never proposed, so such a rung could never be closed)."""
    if split_mode != "connected":
        raise ValueError("close_rungs needs split_intermediates='connected' (the ladder steps that gate).")
    if cutoff_kcal is None:
        raise ValueError("close_rungs needs a barrier cutoff (the last rung).")
    out = [float(r) for r in rungs]
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"close_rungs must rise: {out}.")
    cut = float(cutoff_kcal)
    above = [r for r in out if r > cut + 1e-6]
    if above:
        raise ValueError(f"close_rungs {above} lie above the cutoff {cut:.4f} kcal/mol: species above the cutoff are "
                         "never proposed, so such a rung could never be closed (the cutoff is the last rung).")
    if not out or abs(out[-1] - cut) > 1e-6:
        out.append(cut)
    else:
        out[-1] = cut
    return out


KEEP_LOWER_TS_KCAL = 0.1   # keep_lower_ts: an earlier verified TS this much lower than the lowest direct channel stays
EXPLORE_SEED = 20261208   # leg_explore's draws: random.Random(EXPLORE_SEED * 100003 + pass number)


def scout_pieces(files, engine, charge: int = 0, multiplicity: int = 1, nimages: int = 10) -> dict:
    """{piece file: (highest energy, energy at the start frame, at the end frame, atom count) in Hartree, or an error
    string}: a geodesic interpolation (`mepd.interpolate`, `nimages`) between each piece's two frames, `engine`'s
    energies for all images of all pieces in one call (its own parallelism)."""
    import mepd
    from mepd.qcdata_structure_helpers import read_multiple_structure_from_file

    out, chains = {}, []
    for f in files:
        try:
            fr = read_multiple_structure_from_file(f, charge=charge, spinmult=multiplicity)
            nodes = list(mepd.interpolate(StructureNode(structure=fr[0]), StructureNode(structure=fr[-1]),
                                          nimages=nimages).nodes)
            chains.append((f, nodes, len(fr[0].symbols)))
        except Exception as exc:
            out[f] = f"{type(exc).__name__}: {exc}"[:300]
    flat = [n for _, nodes, _ in chains for n in nodes]
    try:
        if flat:
            engine.compute_energies(flat)
        for f, nodes, n_at in chains:
            E = [float(n.energy) for n in nodes]
            out[f] = (max(E), E[0], E[-1], n_at)
    except Exception:
        # one failed image (an SCF that does not converge) failed the whole batch: each piece on its own, so
        # only a piece whose own images fail is recorded as failed
        for f, nodes, n_at in chains:
            try:
                engine.compute_energies(nodes)
                E = [float(n.energy) for n in nodes]
                out[f] = (max(E), E[0], E[-1], n_at)
            except Exception as exc:
                out[f] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def _open_structure(fp):
    from qcdata import Structure

    return Structure.open(str(fp))


def _xyz_energy(structure) -> Optional[float]:
    """The energy on an xyz file's comment line ("E=<Hartree>", as the explorer writes its TS files)."""
    for line in (getattr(structure, "extras", None) or {}).get("xyz_comments") or []:
        for word in str(line).split():
            if word.startswith("E="):
                try:
                    return float(word[2:])
                except ValueError:
                    pass
    return None


@dataclass
class Subsystem:
    """The molecules a reaction between two whole states takes part in (`subsystem`): its path search, TS,
    IRC and their Hessians run on these atoms alone. The other molecules -- spectators, bonded the same at
    both ends -- stay where they are in `ref`.

    `env` (Hartree) is what the rest of `ref` adds to a subsystem energy, E(ref) - E_subsystem(ref): a TS's
    energy as the network keeps it is E_subsystem(TS) + env, so its barrier from the reactant is the
    subsystem's own and the spectators sit as they do at the reactant. Its free energy counts the
    spectators apart (free_energy: the reacting complex and each spectator alone), as the species' do."""
    atoms: list
    charge: int
    multiplicity: int
    ref: object       # the whole Structure
    env: float

    def clashes(self, node) -> bool:
        """Whether whole structure `node` (put back by `whole`) has a subsystem atom closer to a spectator atom
        than the sum of their covalent radii (closer than a bond): the subsystem needs room a spectator holds,
        so the cut's premise -- spectators that sit apart -- fails and the step is computed on the whole box.
        sb-t24 (40 cut-arm runs, g-xTB): start states never come closer than 1.26 of that sum; IRC ends put
        back closer than 1.0 bonded across the cut when minimized whole in 28 of 65 IRCs, against 4 of 200
        sampled from those at 1.25 or more."""
        from rdkit import Chem

        x = np.asarray(node.structure.geometry, dtype=float)
        sub = np.zeros(len(x), dtype=bool)
        sub[self.atoms] = True
        if sub.all():
            return False
        table = Chem.GetPeriodicTable()
        r = np.array([table.GetRcovalent(str(s)) for s in node.structure.symbols]) * ANGSTROM_TO_BOHR
        d = np.linalg.norm(x[sub][:, None] - x[~sub][None], axis=-1)
        return bool((d < r[sub][:, None] + r[~sub][None]).any())

    def sub(self, node) -> StructureNode:
        from mepd.discovery.mixture import _sub

        return StructureNode(structure=_sub(node.structure, self.atoms, self.charge, self.multiplicity))

    def whole(self, node, frame=None) -> StructureNode:
        """A subsystem structure put back among `ref`'s spectators; its energy, when it has one, + env. Placed
        by the rigid motion that takes `frame` -- a structure in the node's coordinates standing for ref's
        subsystem (the start a computation began from, or the TS of an IRC) -- onto ref's subsystem atoms;
        without one, by its centre of mass alone: a computation that starts from ref's subsystem keeps its
        orientation (an interpolation only centres its start; optimizers and IRCs don't turn it), and a best
        fit of, say, CO2 + H2 onto formic acid would turn them into the spectators."""
        from qcdata import Structure
        from rdkit import Chem

        from mepd.interpolation import _rigid_fit

        x = np.array(self.ref.geometry, dtype=float)
        target, y = x[self.atoms], np.asarray(node.structure.geometry, dtype=float)
        if frame is None:
            w = np.array([Chem.GetPeriodicTable().GetAtomicWeight(str(self.ref.symbols[k])) for k in self.atoms])
            x[self.atoms] = y + (w @ target - w @ y) / w.sum()
        else:
            f = np.asarray(frame.structure.geometry, dtype=float)
            rot, _ = _rigid_fit(f, target)
            x[self.atoms] = (y - f.mean(axis=0)) @ rot + target.mean(axis=0)
        out = StructureNode(structure=Structure(symbols=list(self.ref.symbols), geometry=x,
                                                charge=int(self.ref.charge), multiplicity=int(self.ref.multiplicity)))
        if node._cached_energy is not None:
            out._cached_energy = float(node._cached_energy) + self.env
        return out


def subsystem(a, b, engine, ref=None) -> Optional[Subsystem]:
    """The subsystem of a reaction between whole states `a` and `b` (nodes in one atom order): every molecule
    -- connected piece of the two ends' bond graphs together -- holding an atom whose bonds change, so one
    that relays an atom (a water shuttling a proton) is in it. These are the TS's reacting complex as the
    free energies count it (free_energy.ts_groups, FreeEnergies.parts; their charges too). None when every
    molecule takes part (the reaction runs on the whole, as it always did), and for a QM/MM system or a
    profile's restraints, whose engines number the whole system's atoms.

    `ref` (a node, default `a`): the whole structure the subsystem's results are put back into. Its energy --
    its own, else the E= of the file it was read from, else computed -- is what `env` is measured from."""
    from mepd.discovery.free_energy import FreeEnergies

    if getattr(engine, "region", None) is not None or getattr(engine, "restraints", None):
        return None
    # (from the two ends alone: `a` may be a TS file's frame carrying what another search was optimized on)
    parts = FreeEnergies(None, 298.15).parts(a.structure.model_copy(update={"extras": {}}), True,
                                             (a.structure, b.structure))
    if len(parts) == 1:
        return None
    atoms, charge, mult = parts[0]
    ref = a if ref is None else ref
    e_ref = ref._cached_energy if ref._cached_energy is not None else _xyz_energy(ref.structure)
    if e_ref is None:
        e_ref = engine.compute_energies([StructureNode(structure=ref.structure)])[0]
    cut = Subsystem(list(atoms), int(charge), int(mult), ref.structure, 0.0)
    cut.env = float(e_ref) - float(engine.compute_energies([cut.sub(ref)])[0])
    return cut


def _region_proposals(view: "_View", node, source: int, items: Iterable) -> tuple[list[Proposal], dict]:
    """Products a whole-molecule generator made of a QM/MM system's QM model
    (QM atoms + link H, `region.model_structure`), put back into the full
    system: aligned onto the QM atoms where they are, relaxed briefly
    against the nearby environment (the generator optimized them in vacuum,
    so they can overlap it), the environment left as it is. A product whose
    link hydrogen stopped being a cap (lost its bond to its QM atom, or
    bonded to something else) breaks the QM/MM boundary and is dropped.
    SMILES and bond changes are those of the QM model. Returns (proposals,
    {"kept", "boundary"})."""
    from qcdata import Structure

    from mepd.rigid_alignment import kabsch_align

    region = view.region
    nqm = len(region.qm_atoms)
    symbols = view.symbols(node)
    x0 = view.coords(node)                     # the QM model as it sits in the system (Angstrom)
    edges0 = view.edges(node)
    caps = [(region.qm_atoms.index(q), nqm + k) for k, (q, _) in enumerate(region.links)]
    env = view.environment(node)
    charge, mult = view.charge_mult(node)
    out, n_boundary = [], 0
    for k, item in enumerate(items):
        if not isinstance(item, Structure):
            item = Structure.open(str(item))
        if list(item.symbols) != symbols:
            raise ValueError(f"a product of the QM region lists {len(item.symbols)} atoms, not the QM model's "
                             f"{len(symbols)} in its order (QM atoms, then link H)")
        y = kabsch_align(np.asarray(item.geometry, dtype=float) / ANGSTROM_TO_BOHR, x0)
        edges = _perceived_edges(symbols, y)
        if any((min(q, h), max(q, h)) not in edges or sum(h in e for e in edges) != 1 for q, h in caps):
            n_boundary += 1
            continue
        guess = embed_product(symbols, y, edges, env=env, env_atoms=nqm)
        out.append(Proposal(source, tuple(sorted(edges0 - edges)), tuple(sorted(edges - edges0)),
                            # No Lewis structure for it (e.g. a radical the simple
                            # picture can't place): named after it is optimized,
                            # like an imported product.
                            lewis_smiles(symbols, edges, charge, mult) or f"external-{k}",
                            structure=view.full_structure(node, guess)))
    return out, {"kept": len(out), "boundary": n_boundary}


def _qmmm_region(engine, node):
    from mepd.qmmm import QMMMRegion

    region = getattr(engine, "region", None)
    return region if isinstance(region, QMMMRegion) and len(node.symbols) == region.natoms else None


def _import_generator(path: str) -> Callable:
    module_name, _, attr = str(path).replace(":", ".").rpartition(".")
    if not module_name:
        from mepd.discovery.generators import get_generator

        get_generator(path)   # raises, naming the built-in generators
    return getattr(importlib.import_module(module_name), attr)


def external_proposals(structures: Iterable, source_structure, source: int, start: int = 0) -> list[Proposal]:
    """Proposals from product structures made elsewhere; they must list the
    same elements in the same order as the source. `start`: the number of the
    first (a batch after others of the same species continues their numbering)."""
    from qcdata import Structure

    out = []
    for k, s in enumerate(structures):
        if not isinstance(s, Structure):
            s = Structure.open(str(s))
        if list(s.symbols) != list(source_structure.symbols):
            raise ValueError(f"Product {k} does not list the source's atoms in the same order "
                             f"({len(s.symbols)} vs {len(source_structure.symbols)} atoms); products must "
                             "be atom-mapped to the reactant.")
        s = s.model_copy(update={"charge": source_structure.charge, "multiplicity": source_structure.multiplicity})
        out.append(Proposal(source, (), (), f"external-{start + k}", structure=s))
    return out


# an async run that stopped for one of these ends with what it has (no end-of-run IRC checks or channel sampling)
OUT_OF_TIME = ("time budget", "stop requested", "max species", "settled")

# The "settled" stop of an async run (expand_network's settle_kcal): its predicted product distribution has not
# moved by more than settle_kcal (RT ln of any populated product's ratio to another) over the last SETTLE_S
# seconds and the last SETTLE_UPDATES live kinetics, the seed's proposals are back, every reaction they proposed
# has been searched (its fast TS, its path search if that failed) and no steering single point is out. A product
# is a non-seed species with at least SETTLE_SHARE of the non-seed material at the kinetics' end (below it a share
# counts as SETTLE_SHARE / 10). Chosen on 320 recorded scoreboard runs (team29): stopped there, no run lost a
# channel or got further from experiment; without the seed's searches, furan + maleimide lost its exo adduct (a
# seed path search finds it at 600-1000 s, after minutes of a steady endo-only answer), without the single points
# isoprene + methyl acrylate its meta one.
# Off by default (settle_kcal None) until a cluster gate: a settled answer can still precede the search of a
# structure that changes it.
SETTLE_KCAL = 0.3
SETTLE_S = 30.0
SETTLE_UPDATES = 10
SETTLE_SHARE = 0.01


def _product_shares(final, n: int) -> dict:
    """{species: its share of the non-seed material} of found species 1..n-1 (`final`: amounts at the kinetics'
    end), shares under SETTLE_SHARE / 10 left out."""
    tot = float(sum(final[1:n]))
    if tot <= 0:
        return {}
    return {i: float(final[i]) / tot for i in range(1, n) if float(final[i]) / tot >= SETTLE_SHARE / 10}


def _ratios_moved(a: dict, b: dict, temperature: float) -> float:
    """kcal/mol: the most any product's ratio to another changed from shares `a` to `b` (RT ln), over the products
    with SETTLE_SHARE in either; inf if either has none."""
    from mepd.discovery.free_energy import R_KCAL

    floor = SETTLE_SHARE / 10
    keys = [k for k in a.keys() | b.keys() if a.get(k, 0.0) >= SETTLE_SHARE or b.get(k, 0.0) >= SETTLE_SHARE]
    if not a or not b or not keys:
        return math.inf
    d = [math.log(max(b.get(k, 0.0), floor) / max(a.get(k, 0.0), floor)) for k in keys]
    return R_KCAL * temperature * (max(d) - min(d))


UNVERIFIED_LEFT_OUT = "no IRC check: the run ended before it (its TS may join other species, or none)"


@dataclass
class Species:
    node: StructureNode
    smiles: str
    round: int
    rel_energy_kcal: float = 0.0
    validation: Optional[dict] = None
    loose: bool = False   # minimized only to the proposals' loose threshold so far
    known: Optional[str] = None   # the earlier run's folder it was taken from (--known), not found here
    t_found: float = field(default_factory=_now)   # recording only: when it joined the network
    # split_intermediates connected/optimistic: how it joined ({"source": "split", "pair": [a, b], "piece": file}); else None
    found_by: Optional[dict] = None


@dataclass
class ProposedEdge:
    source: int
    proposal: Proposal
    outcome: str  # "new_species", "known_species", "reverted", "not_minimum", "failed"
    target: Optional[int] = None  # species index it optimized to
    intended: Optional[bool] = None  # landed on the proposed connectivity
    error: str = ""
    # recording only (summary.json, reactions[*]): when its outcome was known, its generator batch (a batched
    # generator's, counted from 1), and why its pair got no search ({"reason", "value_kcal", "cutoff_kcal", ...})
    t: float = field(default_factory=_now)
    batch: Optional[int] = None
    not_searched: Optional[dict] = None


@dataclass
class ExpansionResult:
    species: List[Species] = field(default_factory=list)
    edges: List[ProposedEdge] = field(default_factory=list)
    rounds: List[dict] = field(default_factory=list)
    rejected: List[StructureNode] = field(default_factory=list)  # not minima after the Hessian check
    steps: list = field(default_factory=list)  # flux steering: verified elementary steps (kinetics.Step)
    kinetics: object = None  # flux steering: the latest kinetics.KineticsResult
    channels_log: list = field(default_factory=list)  # each sampled step's TSs before and after channel sampling
    # earlier runs taken as known (`known`): {"used", "skipped", "reused"}; None without any
    known: Optional[dict] = None
    # recording only (docs/network-expansion.md, "What a run records"): every TS found that is no step of the
    # network, with why; and what the final kinetics rest on per species and step (expand_network._final_record)
    steps_removed: list = field(default_factory=list)
    record: Optional[dict] = None

    def connections(self) -> list[tuple[int, int]]:
        """Distinct (source, product) species pairs to connect by path search."""
        pairs = []
        for e in self.edges:
            if e.target is not None and e.target != e.source:
                pair = (min(e.source, e.target), max(e.source, e.target))
                if pair not in pairs:
                    pairs.append(pair)
        return pairs


# Engines whose minimizer takes a force threshold (`fmax`, eV/Angstrom).
_FMAX_ENGINES = ("GXTBCalculator", "ASEEngine", "ModifiedEngine")


def _takes_fmax(engine) -> bool:
    return any(c.__name__ in _FMAX_ENGINES for c in type(engine).__mro__)


def _propose_progress(src: int, **extra) -> Callable:
    """A propose job's progress for the live view: `phase(name, **counts)` rewrites live/propose_<src>.json
    with its phase now ("generate" -- the reactor's MD --, "minimize", "hessian", "done"), its counts, and
    when each phase began. It only writes that file (nothing without a live viewer): the job is unchanged."""
    import time

    from mepd.progress import write_live_state

    began: dict = {}

    def phase(name: str, **counts) -> None:
        began.setdefault(name, time.time())
        write_live_state(f"propose_{src}", "phase", {"species": src, "phase": name, **extra, **counts,
                                                     "began": dict(began)})
    return phase


def _optimize(engine, nodes: list[StructureNode], maxiter: int, on_event: OnEvent,
              on_start: Callable[[int], None] = lambda k: None, fmax: Optional[float] = None) -> list:
    """Optimized node (or an exception) per input, isolating failures.
    `on_start(k)` is called as optimization k (0-based) starts. `fmax`: stop
    at this largest force (eV/Angstrom) instead of the engine's own threshold."""
    keywords = {"coordsys": "cart", "maxiter": int(maxiter)}
    if fmax:
        keywords["fmax"] = float(fmax)
    batch = getattr(engine, "compute_geometry_optimizations", None)
    if callable(batch) and len(nodes) > 1:
        for k in range(len(nodes)):
            on_start(k)
        try:
            trajs = batch(nodes, keywords=keywords)
            if len(trajs) == len(nodes):
                _emit(on_event, "candidate_done", index=len(nodes), total=len(nodes))
                return [t[-1] if t else ValueError("empty trajectory") for t in trajs]
        except Exception:
            pass
    out = []
    for k, node in enumerate(nodes, start=1):
        on_start(k - 1)
        try:
            try:
                traj = engine.compute_geometry_optimization(node, keywords=keywords)
            except TypeError:
                traj = engine.compute_geometry_optimization(node)
            out.append(traj[-1] if traj else ValueError("empty trajectory"))
        except Exception as exc:
            out.append(exc)
        _emit(on_event, "candidate_done", index=k, total=len(nodes))
    return out


_OUTCOME_LABEL = {"new_species": "new species", "known_species": "known species", "reverted": "back to source",
                  "not_minimum": "not a minimum", "failed": "failed"}


def _morph_frames(job) -> list[str]:
    """xyz frames of a geodesic interpolation (Zhu, Thompson & Martinez,
    J. Chem. Phys. 150, 164103 (2019)) from structure a to b, moved as one
    rigid body so the first frame sits on `reference` (Bohr). A plain
    function of plain data, so it runs in a worker process."""
    from qcdata import Structure

    from mepd.chainhelpers import run_geodesic

    symbols, charge, mult, xa, xb, reference, nimages = job
    sub = StructureNode._global_graph_atoms
    if sub is not None and len(symbols) == sub[1]:
        # A QM/MM system: geodesic over the QM atoms, the environment moved
        # linearly (a geodesic over thousands of atoms is far too slow).
        qm = list(sub[0])
        sa, sb = (StructureNode(structure=Structure(symbols=[symbols[i] for i in qm], geometry=np.asarray(x)[qm]),
                                has_molecular_graph=False) for x in (xa, xb))
        try:
            qm_frames = [np.asarray(n.coords) for n in run_geodesic([sa, sb], nimages=nimages, align=False)]
        except Exception:
            qm_frames = [np.asarray(xa)[qm] + t * (np.asarray(xb)[qm] - np.asarray(xa)[qm])
                         for t in np.linspace(0, 1, nimages)]
        coords = []
        for k, q in enumerate(qm_frames):
            t = k / max(1, len(qm_frames) - 1)
            c = np.asarray(xa, dtype=float) + t * (np.asarray(xb, dtype=float) - np.asarray(xa, dtype=float))
            c[qm] = q
            coords.append(c)
        a = StructureNode(structure=Structure(symbols=list(symbols), geometry=np.asarray(xa), charge=charge,
                                              multiplicity=mult), has_molecular_graph=False)
        nodes = [a] * len(coords)
    else:
        a, b = (StructureNode(structure=Structure(symbols=list(symbols), geometry=np.asarray(x), charge=charge,
                                                  multiplicity=mult)) for x in (xa, xb))
        try:
            nodes = list(run_geodesic([a, b], nimages=nimages))
        except Exception:
            nodes = [a, b]
        coords = [np.asarray(n.coords, dtype=float) for n in nodes]
    shift = coords[0].mean(axis=0)
    u, _, vt = np.linalg.svd((coords[0] - shift).T @ reference)
    rot = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return [n.structure.model_copy(update={"geometry": (c - shift) @ rot}).to_xyz() for n, c in zip(nodes, coords)]


class _LiveReactions:
    """Live view (web UI): one stream per proposed reaction, animating the
    source turning into the product by geodesic interpolation -- into the
    proposed guess while it waits and optimizes, then into what it
    optimized to. Costs nothing when nobody is watching."""

    def __init__(self, seed: StructureNode, seed_energy: float, nimages: int = 16, workers: int = 1):
        from mepd import progress

        self._progress = progress
        self.enabled = progress._stream_path("probe") is not None
        self.e0 = seed_energy
        self.nimages = nimages
        self.workers = max(1, int(workers))
        self._streams: dict[int, str] = {}
        self._frames_of: dict[int, list] = {}   # proposal -> seed-to-guess frames
        self._pool = None
        self._pending: list = []
        # Every animation starts from the seed in one fixed pose (centred,
        # principal axes along x, y, z), so they all begin in the same place.
        x = np.asarray(seed.coords, dtype=float)
        x = x - x.mean(axis=0)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        if np.linalg.det(vt) < 0:
            vt[-1] *= -1
        self.reference = x @ vt.T

    def job(self, a: StructureNode, b: StructureNode):
        st = a.structure
        return (list(st.symbols), int(st.charge), int(st.multiplicity), np.asarray(a.coords, dtype=float),
                np.asarray(b.coords, dtype=float), self.reference, self.nimages)

    def _submit(self, job, done: Callable[[list], None]) -> None:
        """Compute frames off the main loop (forked workers when that is safe,
        else threads) and hand them to `done` when ready."""
        if self._pool is None:
            from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

            from mepd.cli_common import _unsafe_to_fork

            if self.workers > 1 and _unsafe_to_fork() is None:
                import multiprocessing

                self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("fork"))
            else:
                self._pool = ThreadPoolExecutor(1)
        fut = self._pool.submit(_morph_frames, job)
        fut.add_done_callback(lambda f: done(f.result() if f.exception() is None else []))
        self._pending.append(fut)

    def close(self) -> None:
        """Wait for the last animations, so every stream ends finished."""
        if self._pool is not None:
            for fut in self._pending:
                try:
                    fut.result()
                except Exception:
                    pass
            self._pool.shutdown(wait=True)
            self._pool = None

    def _write(self, p: Proposal, species, frames: list, *, status: str, outcome=None,
               product_kcal=None, product_smiles=None, note: str = "") -> None:
        stream = self._streams.setdefault(id(p), f"rxn{len(self._streams) + 1:04d}")
        src = species[p.source]
        sym = list(src.node.symbols)
        bonds = [f"−{sym[i]}{i}–{sym[j]}{j}" for i, j in p.broken] + [f"+{sym[i]}{i}–{sym[j]}{j}" for i, j in p.formed]
        # An external generator's proposal is named "external-<k>", not a SMILES:
        # never draw by that name (the live view showed broken images).
        fallback = None if p.smiles.startswith("external-") else (p.smiles or None)
        self._progress.write_morph(
            stream, frames, label=f"#{int(stream[3:])} from species {p.source}",
            caption=(" ".join(bonds) or "from the external generator") + note,
            status=status, finished=status in ("done", "failed"), outcome=outcome,
            energies_kcal=(src.rel_energy_kcal, product_kcal),
            reactant_smiles=src.smiles or self._drawable(src.node.structure),
            product_smiles=product_smiles or fallback,
            extra={"source": p.source, "bonds": " ".join(bonds)})

    def _event(self, edge: ProposedEdge, species) -> None:
        """A new species (or a new link between two known ones) as soon as
        it is accepted, so a viewer can add it to its network right away."""
        src = species[edge.source]
        sym = list(src.node.symbols)
        p = edge.proposal
        caption = " ".join([f"−{sym[i]}{i}–{sym[j]}{j}" for i, j in p.broken]
                           + [f"+{sym[i]}{i}–{sym[j]}{j}" for i, j in p.formed])
        if edge.outcome == "new_species":
            s = species[edge.target]
            self._progress.append_live_event({
                "event": "species", "index": edge.target, "parent": edge.source, "smiles": s.smiles,
                "energy_hartree": float(s.node.energy), "rel_energy_kcal": s.rel_energy_kcal, "round": s.round,
                "validation": s.validation, "xyz": s.node.structure.to_xyz(), "caption": caption})
        elif edge.outcome == "known_species" and edge.target is not None and edge.target != edge.source:
            self._progress.append_live_event({
                "event": "reaction", "source": edge.source, "target": edge.target, "caption": caption})

    def propose(self, p: Proposal, species, frames: Optional[list] = None, status: str = "queued") -> None:
        if not self.enabled:
            return
        if frames is not None:
            self._frames_of[id(p)] = frames
        frames = self._frames_of.get(id(p))
        if frames is None:  # not built with the guess (external generator): make it now
            frames = _morph_frames(self.job(species[p.source].node, StructureNode(structure=p.structure)))
            self._frames_of[id(p)] = frames
        self._write(p, species, frames, status=status)

    def prepare(self, proposals: list, species) -> None:
        """Animations of proposals made without one (an external generator's), all at once on the
        animation workers -- built one after another in the main loop they held up every round
        (50 collision products of a 23-atom system: ~13 minutes before the first optimization)."""
        if not self.enabled:
            return
        todo = [p for p in proposals if id(p) not in self._frames_of and p.frames is None]
        if not todo:
            return
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        from mepd.cli_common import _unsafe_to_fork

        jobs = [self.job(species[p.source].node, StructureNode(structure=p.structure)) for p in todo]
        width = max(1, min(self.workers, len(jobs)))
        if width > 1 and _unsafe_to_fork() is None:
            import multiprocessing

            pool = ProcessPoolExecutor(width, mp_context=multiprocessing.get_context("fork"))
        else:
            pool = ThreadPoolExecutor(width)
        with pool:
            for p, frames in zip(todo, pool.map(_morph_frames, jobs)):
                self._frames_of[id(p)] = frames

    def optimizing(self, p: Proposal, species) -> None:
        self.propose(p, species, status="running")

    def _drawable(self, structure) -> Optional[str]:
        """`_display_smiles`, remembered per geometry (the seed recurs in every record)."""
        cache = self.__dict__.setdefault("_smiles_cache", {})
        key = id(structure)
        if key not in cache:
            cache[key] = (structure, _display_smiles(structure))
        return cache[key][1]

    def finish(self, edge: ProposedEdge, species, product: Optional[StructureNode] = None) -> None:
        if not self.enabled:
            return
        self._event(edge, species)
        p = edge.proposal
        node = product if product is not None else (
            species[edge.target].node if edge.target is not None else StructureNode(structure=p.structure))
        try:
            kcal = (float(node.energy) - self.e0) * HARTREE_TO_KCAL_PER_MOL
        except Exception:
            kcal = None
        note = " · relaxed to a different product than proposed" if edge.intended is False else ""
        if edge.error:
            note += f" · {edge.error}"
        write = lambda frames: self._write(  # noqa: E731
            p, species, frames or self._frames_of.get(id(p)) or [], status="failed" if edge.outcome == "failed" else "done",
            outcome=_OUTCOME_LABEL.get(edge.outcome, edge.outcome), product_kcal=kcal,
            product_smiles=(species[edge.target].smiles if edge.target is not None else None)
            or self._drawable(node.structure), note=note)
        self._submit(self.job(species[p.source].node, node), write)


def _build_guesses(props: list[Proposal], node: StructureNode, coords: np.ndarray, live, workers: int,
                   view: Optional[_View] = None) -> None:
    """Each proposal's 3D guess (and, for a watching live view, its
    seed-to-guess animation), across `workers` forked processes."""
    from mepd.cli_common import _fork_map

    view = view or _View()
    symbols = view.symbols(node)
    edges = view.edges(node)
    env = view.environment(node)
    nfeel = len(view.region.qm_atoms) if view.region else None

    def build(k):
        p = props[k]
        guess = embed_product(symbols, coords, (edges - set(p.broken)) | set(p.formed), env=env, env_atoms=nfeel)
        frames = None
        if live.enabled:
            structure = view.full_structure(node, guess)
            frames = _morph_frames(live.job(node, StructureNode(structure=structure, has_molecular_graph=False)))
        return guess, frames

    for p, (guess, frames) in zip(props, _fork_map(build, list(range(len(props))), workers)):
        p.structure = view.full_structure(node, guess)
        p.frames = frames


def _generator_cutoff(generator, options: dict, access_cutoff_kcal, species) -> dict:
    """The reactor generator's options for expanding `species`: what is left of the access cutoff above it
    (its rel_energy_kcal above the seed), so products that can't be reached within the cutoff don't hold up
    its convergence."""
    if str(generator).strip().lower() != "reactor" or access_cutoff_kcal is None:
        return options
    return {**options, "cutoff_kcal": float(access_cutoff_kcal) - float(species.rel_energy_kcal)}


def deciding_window(steps, g, populated, temperature: float, margin_kcal: float = LEVEL_MARGIN_KCAL) -> dict:
    """procedure="staged": the steps that decide where each populated species' material goes. `steps`: (index,
    a, b, TS free energy) of the IRC-verified open steps; `g`: the species' free energies (Hartree, the
    explorer's own level). Of each species in `populated`, the steps out of it whose barrier lies within
    RT ln 100 + `margin_kcal` of the lowest one out of it (RT ln 100: a step that far up carries 1 % of the
    lowest's rate; the margin: how far the steering level moves one TS against another).
    {step index: {"width_kcal", "of": [{"species", "barrier_kcal", "lowest_kcal"}]}}."""
    import math

    width = 1.987204259e-3 * float(temperature) * math.log(100.0) + float(margin_kcal)
    out: dict = {}
    for s in sorted(populated):
        mine = [(m, (float(g_ts) - float(g[s])) * HARTREE_TO_KCAL_PER_MOL) for m, a, b, g_ts in steps if s in (a, b)]
        low = min((b for _, b in mine), default=None)
        for m, b in mine:
            if b - low <= width:
                out.setdefault(m, {"width_kcal": width, "of": []})["of"].append(
                    {"species": s, "barrier_kcal": b, "lowest_kcal": low})
    return out


def lent_shifts(known: dict, neighbours: dict) -> dict:
    """procedure="staged": a steering shift for each structure that has none of its own (the keys of
    `neighbours`): the median of the shifts of its neighbours that have one (`known`: structure -> shift), else
    of every known shift, else 0. Shifts are relative to the seed, so a structure whose only shifted neighbour
    is the seed is lent exactly 0."""
    import statistics

    everything = statistics.median(known.values()) if known else 0.0
    out = {}
    for i, near in neighbours.items():
        got = [known[j] for j in near if j in known]
        out[i] = statistics.median(got) if got else everything
    return out


def _propose_structures_at_once(frontier, result, generator, generator_options, products_file, view,
                                max_products, workers, access_cutoff_kcal=None) -> dict:
    """A structures generator's products for every frontier species, run concurrently.

    One species at a time leaves CPUs idle: a nanoreactor species runs only its
    `n_seeds` trajectories. Here as many species run at once as `workers` allows
    (each with its seeds), so a round's proposals take about one species' time.
    Returns {species index: items}; species it doesn't cover are proposed in the loop.
    """
    from mepd.discovery.generators import get_generator, is_named

    if products_file is not None or view.region is not None or len(frontier) < 2 or not is_named(generator):
        return {}
    gen = get_generator(generator)
    if gen.kind != "structures":
        return {}
    gen.check()
    opts = dict(generator_options or {})
    per_species = max(1, int(opts.get("n_seeds", 1) or 1))
    if "parallel" in opts:
        per_species = max(1, min(per_species, int(opts["parallel"] or per_species)))
    width = max(1, min(len(frontier), int(workers) // per_species))
    if width < 2:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    if "parallel" in opts or "parallel" in gen.options:
        # each species gets its share of the workers: `width` species each with all of them (a generator's
        # default) oversubscribed the CPUs `width` times over (9 x 48 processes on 48 cores)
        opts["parallel"] = max(1, int(workers) // width)

    def one(src):
        try:
            return gen.propose(result.species[src].node.structure, max_products=max_products,
                               options=_generator_cutoff(generator, dict(opts), access_cutoff_kcal,
                                                         result.species[src]))
        except Exception:
            return None   # the loop retries it on its own and reports the error there

    with ThreadPoolExecutor(max_workers=width) as pool:
        got = dict(zip(frontier, pool.map(one, frontier)))
    return {k: v for k, v in got.items() if v is not None}


_STATE_VERSION = 1


_STEER_ENGINES: tuple = ()


def _steer_init(engine, steer_engine) -> None:
    """The spawned process a GPU steering level runs in gets both engines once, so the model is loaded once."""
    global _STEER_ENGINES
    _STEER_ENGINES = (engine, steer_engine)


def _steer_point(item) -> "dict | str":
    """One steering single point (energy_refine._single_point) in that
    process; a failure comes back as its message."""
    from mepd.discovery.energy_refine import _single_point

    try:
        return _single_point(item, *_STEER_ENGINES)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _state_fingerprint(engine, steer_engine, steer, kin, access_cutoff_kcal, generator, generator_options,
                       products_file) -> dict:
    """The settings a saved exploration was made with that decide its network: a resume must use the same.
    (How many rounds, species, workers or processes per generator are not among them.)"""
    import re

    from mepd.discovery.energy_refine import _level

    def level(eng):   # how many processes or threads an engine uses doesn't change the network
        return re.sub(r"\('n_(parallel|threads)', '[^']*'\)(, )?", "", _level(eng)) if eng is not None else None

    return {"engine": level(engine), "steer_engine": level(steer_engine),
            "steer": steer, "kinetics": {k: kin[k] for k in sorted(kin)}, "access_cutoff_kcal": access_cutoff_kcal,
            "generator": str(generator), "products_file": products_file,
            "generator_options": {k: str(v) for k, v in sorted((generator_options or {}).items()) if k != "parallel"}}


def _write_state(fp: Path, state: dict) -> None:
    """Pickle `state` to `fp` atomically: a run killed mid-write keeps the previous state."""
    import pickle

    fp = Path(fp)
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(fp.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"version": _STATE_VERSION, **state}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(fp)


def _load_state(fp: Optional[Path], fingerprint: dict) -> dict:
    import pickle

    if fp is None or not Path(fp).is_file():
        raise ValueError(f"Nothing to resume: no saved exploration at {fp}.")
    with open(fp, "rb") as fh:
        state = pickle.load(fh)
    if state.get("version") != _STATE_VERSION:
        raise ValueError(f"{fp} was saved by another version of mepd (state version {state.get('version')}, "
                         f"this one reads {_STATE_VERSION}); it can't be resumed.")
    keys = list(fingerprint) + [k for k in ("known", "procedure") if k in state["fingerprint"] and k not in fingerprint]
    differ = [k for k in keys if state["fingerprint"].get(k) != fingerprint.get(k)]
    if differ:
        raise ValueError("The saved exploration was made with other settings; resume it with the ones it was "
                         "saved with. Differs: " + "; ".join(
                             f"{k}: saved {state['fingerprint'].get(k)!r}, now {fingerprint.get(k)!r}" for k in differ))
    return state


def expand_network(
    seed: StructureNode, engine, *, rounds: int = 1, energy_window_kcal: float = 60.0,
    generator: str = "bond-rules", generator_options: Optional[dict] = None,
    products_file: Optional[str] = None, maxiter: int = 500, n_break: int = 2, n_form: int = 2,
    form_distance: float = 4.0, max_products: int = 50, allow_radicals: bool = False,
    allow_zwitterions: bool = False, max_species: int = 200, validate_minima: Optional[dict] = None,
    workers: int = 1, minimize_seed: bool = True, steer: str = "window", connect: Optional[Callable] = None,
    kinetics: Optional[dict] = None, on_event: OnEvent = None, target: Optional[StructureNode] = None,
    access_cutoff_kcal: Optional[float] = None, reroute_attempts: int = 3, max_expand_per_round: int = 10,
    checkpoint: Optional[Callable] = None, refine: Optional[Callable] = None,
    verify: Optional[Callable] = None, proposal_fmax: Optional[float] = 0.05,
    steer_engine=None, steer_save_dir: Optional[Path] = None,
    state_file: Optional[Path] = None, resume: bool = False, schedule: str = "rounds",
    time_budget_s: Optional[float] = None, known: Optional[dict] = None, settle_kcal: Optional[float] = None,
    procedure: str = "classic", split_intermediates: str = "populated", leg_filter: str = "off",
    leg_order: str = "registered", leg_batch: int = 0, leg_explore: int = 0,
    keep_lower_ts: bool = False, channels_retry: str = "none",
    close_rungs: Optional[Sequence[float]] = None, close_at: Optional[float] = None,
) -> ExpansionResult:
    """Breadth-first network expansion from `seed`. Each round proposes
    products of every species found in the previous round (within
    `energy_window_kcal` of the seed), optimizes them, and adds the ones
    that are new species. Species identity is connectivity + stereo
    (conformers of one species are merged). A proposal whose SMILES is an
    already-known species becomes an edge to it without being optimized
    again. `validate_minima` ({"frequency_cutoff", "rescue_displacement"})
    Hessian-checks every new species before it is accepted.

    `steer` decides which species the next round expands:
      * "window": every new species within `energy_window_kcal` of the seed;
      * "flux": after each round, `connect(pairs, species_nodes)` finds a
        verified TS for every new reaction (returning, per elementary step,
        {"start", "end", "ts", "label", "files"}; IRC ends that are no known
        species join the network as intermediates), microkinetics runs on
        every verified step (`kinetics`: temperature, time_s, threshold;
        see mepd.discovery.kinetics), and only species whose concentration
        flux reaches the threshold are expanded. The network stops growing
        when none does.
      * "access": like "flux", every new reaction gets a verified TS, but a
        species is expanded when the network-wide accessibility (the best
        route over every verified step found by any search; see
        mepd.network_aware.accessibility) reaches it climbing at most
        `access_cutoff_kcal` out of a well AND the microkinetics on the
        network so far (from the seed, at `kinetics` temperature and time)
        puts material into it: its peak concentration or its concentration
        flux reaches `kinetics["threshold"]` (Bensberg & Reiher's two
        criteria). At most `max_expand_per_round` are expanded per round,
        the most populated first. Proposed products lying more than the
        cutoff above the seed are not connected (no route can reach them
        within it). A hotter or longer reaction (a larger cutoff, faster
        rates) explores more.

    `verify` (with steer="access"): steps `connect` returns with
    files["verified"] = False (a TS optimized without an IRC) enter the
    kinetics at once; after each round, those touching a populated species
    get an IRC (`verify([(step index, ts file)])` -> [(index, start, end) or
    None ends]), are moved to the species the IRC actually connects, or
    dropped if it fails, and the kinetics run again.

    `target`: a product to reach. The seed -> target pair is connected first
    (a two-ended recursive search; its intermediates join the network), and
    expansion then proceeds from every species within reach. With
    steer="access", a target the network can't yet reach within the cutoff
    (the route found climbs too high) is rerouted: each round, up to
    `reroute_attempts` of the most accessible species not yet tried get a
    two-ended search towards the target, and species on the target's side
    (connected to it by steps whose TS lies within floor + cutoff, and
    themselves within it) are expanded too, so routes around the blocking
    step can meet from both ends.

    `proposal_fmax` (eV/Angstrom): proposals are minimized only to this
    largest force -- enough to tell which species a proposal is and where its
    energy lies against the cutoff, and a floppy collision complex that would
    take hundreds of tight steps no longer holds up its round. Species whose
    free energies the kinetics need are minimized tightly (the engine's own
    threshold) first; IRC ends always are. None or 0: tight from the start.
    Engines without a force threshold (_takes_fmax) always minimize their own way.

    `steer_engine` (steer="flux"/"access"): a higher level of theory (e.g.
    DFT) whose single points steer: every species and TS the kinetics use
    gets G = G_explorer + (E_high - E_low) at the explorer's geometry (as
    mepd.discovery.energy_refine "single-point"), so which species are
    expanded and which steps get channel sampling follow the higher level's
    flux. Each geometry is computed once (kept in `steer_save_dir` when
    given, so a rerun picks them up). Which species lie within the barrier
    cutoff, and the live ranking of path-search pieces, stay at the
    explorer's level.

    `state_file`: the whole exploration (network, what was connected and
    searched, Hessian and steering caches, where in a round it is) is saved
    there at every stage of a round, and every couple of minutes while pairs
    are being connected. `resume`: carry on from it -- a run cut off by a time
    limit loses only the path searches of the pairs it had not finished, and
    `rounds` can be raised to grow a finished network further. The settings
    that decide the network (engines, steering, kinetics, cutoff, generator)
    must be the ones it was saved with.

    `schedule="async"` (steer="access", a connector with its own jobs: the
    HorizontalConnector) drops the rounds: a species' proposals are a job in
    the connector's queue, started the moment the live kinetics populate it
    within reach, and the pairs to its products join the same queue as they
    come in. IRC checks, channel sampling, the pieces it leaves at its depth
    limit and steering single points are jobs of the same queue too, each
    queued the moment the live kinetics (steered by the single points back so
    far) ask for it: no stage waits for another. No distance from the seed
    caps the growth (`rounds` is not used): the queue ends when the kinetics
    ask for nothing more ("converged"), when the predicted product
    distribution has settled ("settled": no populated product's ratio to
    another moved by more than `settle_kcal`, RT ln, over the last SETTLE_S
    seconds and SETTLE_UPDATES live kinetics, with the seed's proposals all
    searched and no steering single point out; None or 0: never), or when
    `time_budget_s`, a stop request or `max_species` runs out -- then no new
    job starts and the running ones are cancelled (one record in `rounds`, its
    "stopped" saying which).

    `known` ({"runs": [mepd.discovery.known.KnownRun], "skipped": [{"folder", "why"}], "dir": Path}): earlier
    expansions at this level of theory, taken as they are instead of being computed again. A seed that is one of
    their species takes its structure and energy (no minimization). Each run's atoms are mapped onto the seed's
    (known.atom_order: it must have the seed among its species), its species join the network (one that is a
    species already: its lower conformer is kept), its steps too with their TS and IRC files, written to "dir"
    in this run's atom order (an unverified one still gets its IRC check), and its pairs count as connected (no
    new TS or path search), its channel-sampled pairs as sampled and the species its generator ran on, but the
    seed, as expanded. Its steering single points (when the steering level is this run's) and Hessian
    corrections (at this run's temperature and standard state) are taken by their cache keys. Its species do
    not count towards `max_species`. `result.known` records what was used, skipped and why, and how much.

    `procedure="staged"` (schedule="async", free-energy kinetics; "classic", the default, is everything above):
    the comparisons with `access_cutoff_kcal` -- reach, open steps, the proposed pairs connected, channel and
    rotamer triggers, queue priorities -- are made on the explorer's own free energy (electronic energy + the
    kinetics' thermal correction) above the seed's, the scale the kinetics run on, wherever a thermal correction
    exists or is computed; IRC-end species and the reactor's cutoff are judged on the electronic energy against
    the cutoff + PROVISIONAL_MARGIN_KCAL. A structure
    whose thermal correction is not known yet is not closed for that: within PROVISIONAL_MARGIN_KCAL of the
    cutoff on its electronic energy its Hessian is computed and the free energy decides; above that it is
    closed provisionally (recorded: `closed.provisional`, `not_searched.provisional`). A proposed product
    within the margin gets its Hessian as a job of the queue before its pair is searched: its free energy
    decides whether the pair is searched and sampled at all.

    `leg_filter="band"` (with split_intermediates="connected"): each leg gets an estimate of its top from the band it
    was split from (`piece_band_deltas`): E_rel of its connected end + the band's rise inside the piece above that
    end (the lowest over its pieces). The gate then takes max(estimate, higher end) as the leg's top; a leg that passes
    at its higher end but not at its estimate is "above_estimate" (listed, tested again every pass). The front is
    taken lowest estimate first; rounds[*]["obligation_passes"] records its size per pass. Default "off".

    `leg_order="scout"` (with split_intermediates="connected"): the legs that pass the gate are searched lowest scout
    first. A leg's scout is the lowest, over its pieces, of the highest energy along a 10-image geodesic interpolation
    between the piece's two end frames (this run's engine), relative to the seed (a subsystem piece through its
    lower-energy end and the leg's lower-energy species); it orders, never filters: a leg whose scout fails is
    searched last. `leg_batch` N > 0: a pass searches at most N legs (in the order above, else today's), the others
    stay open for the next pass with its gate and scouts. `leg_explore` R > 0 (with scout order and a batch): the
    pass also searches R legs drawn uniformly at random from the other gate-passing legs (random.Random seeded from a
    fixed integer and the pass number, over the legs sorted by (a, b)), so the tail of the order gets data too.
    Defaults ("registered", 0, 0): today's behaviour.

    `keep_lower_ts`: when a pair's channel sampling returns direct channels, an earlier verified step of the pair
    (not a path peak) whose TS lies more than KEEP_LOWER_TS_KCAL below the lowest of them stays (by default every
    earlier step of the pair is replaced). channels_log records them ("kept_lower").

    `channels_retry="neb"` (with a `refine` that has `.retry`): after a channel sampling that gave no verified direct
    step within the cutoff but rejected at least one saddle within it because both its IRC ends are the same species,
    the conformer pairs that gave those saddles are searched once more with NEB (`refine.retry`); verified steps join
    as the call's own would. "Within the cutoff": with split_intermediates="connected" the gate's own test (the
    route over that energy keeps its span within the cutoff, `_leg_ok`), else the energy above the seed; no cutoff:
    always. One retry per call; channels_log records it ("retry").

    `close_rungs` (with split_intermediates="connected"): a closure ladder. The connected gate for legs and known
    steps applies at rising levels c_1 < ... < c_K (the cutoff is always the last; `check_close_rungs`): when a
    pass finds nothing to do at the current rung, the rung is recorded closed (rounds[*]["ladder"]) and the next
    rung starts; every search is kept, so the ladder only orders the work. Proposals, kinetics, the species gate,
    the ledger (always judged at the cutoff) and the proposed pairs of populated species are as without it. Each
    refinement starts again at the first rung. `close_at` (a rung): refinement ends once that rung is closed.
    `result.ladder` says how far the last refinement closed and why it ended.

    `split_intermediates` (steer="access" with `refine`): what happens to the intermediates where a path search
    split. "populated" (default): as above -- a piece left at a channel search's depth limit is searched only
    once the kinetics put material at one of its ends, and its far end becomes a species only then. Otherwise
    every piece's two ends are minimized and registered at once (a new species records `found_by`), and each pair
    of neighbouring minima (u, v) is a leg ("obligation") sampled by its own `refine` call (a channels call per
    leg) once the gate lets it through; the same gate, not the population, decides which known steps (TS within
    `access_cutoff_kcal`) get channel sampling and which pieces the connector runs:
      * "connected": one end is connected to the seed over verified steps (the explorer's measure,
        `accessibility`: the route's largest climb out of a preceding well within the cutoff, as `kinetic_reach`),
        and that route continued over the leg's higher end (a known step: over its own TS) to the other end stays
        within it. Open legs carry no weight; a leg whose sampling connects nothing ("undecided") leaves its far end
        unconnected, and its own pieces become legs under the same rule.
      * "optimistic": both ends lie within the cutoff on the best route (`accessibility`) over the steps found
        and the open legs, each open leg counted at the higher of its two ends' energies. Much wider (on one
        glycine 34x the channels calls of "connected" for the same connected set); kept for comparison.
    With schedule="rounds" the sampling repeats until no leg passes the gate (or `time_budget_s` runs out: those
    left open are listed); rounds[*]["obligations"] records it. With schedule="async" only the gates change (its
    channel pieces run inside the connector)."""
    if procedure not in ("classic", "staged"):
        raise ValueError(f"procedure must be 'classic' or 'staged', got {procedure!r}.")
    staged = procedure == "staged"
    if split_intermediates not in ("populated", "connected", "optimistic"):
        raise ValueError("split_intermediates must be 'populated', 'connected' or 'optimistic', "
                         f"got {split_intermediates!r}.")
    split_mode = split_intermediates
    if leg_filter not in ("off", "band"):
        raise ValueError(f"leg_filter must be 'off' or 'band', got {leg_filter!r}.")
    band_filter = leg_filter == "band" and split_mode == "connected"
    if leg_order not in ("registered", "scout"):
        raise ValueError(f"leg_order must be 'registered' or 'scout', got {leg_order!r}.")
    scout_order = leg_order == "scout" and split_mode == "connected"
    batch_legs = int(leg_batch) if split_mode == "connected" and int(leg_batch or 0) > 0 else 0
    explore_legs = int(leg_explore) if scout_order and batch_legs and int(leg_explore or 0) > 0 else 0
    if channels_retry not in ("none", "neb"):
        raise ValueError(f"channels_retry must be 'none' or 'neb', got {channels_retry!r}.")
    retry_neb = channels_retry == "neb" and getattr(refine, "retry", None) is not None
    ladder = None
    if close_rungs:
        ladder = check_close_rungs(close_rungs, access_cutoff_kcal, split_mode)
        if close_at is not None and not any(abs(float(close_at) - r) <= 1e-6 for r in ladder):
            raise ValueError(f"close_at {close_at} is not one of the rungs {ladder} (the cutoff is the last rung).")
    elif close_at is not None:
        raise ValueError("close_at needs close_rungs.")
    if schedule not in ("rounds", "async"):
        raise ValueError(f"schedule must be 'rounds' or 'async', got {schedule!r}.")
    if schedule == "async":
        from mepd.discovery.generators import is_named as is_named_generator

        why = ("steer='access'" if steer != "access" else
               "a connector that runs the explorer's jobs (HorizontalConnector)" if not hasattr(connect, "register")
               else "no target (a two-ended start runs in rounds)" if target is not None
               else "a named generator (no products file)" if products_file is not None or not is_named_generator(generator)
               else None)
        if why:
            raise ValueError(f"schedule='async' needs {why}.")
    if steer not in ("window", "flux", "access"):
        raise ValueError(f"steer must be 'window', 'flux' or 'access', got {steer!r}.")
    if steer in ("flux", "access") and connect is None:
        raise ValueError(f"steer={steer!r} needs a `connect` callback that finds each reaction's TS.")
    if steer == "access" and access_cutoff_kcal is None:
        raise ValueError("steer='access' needs access_cutoff_kcal.")
    kin = {"temperature": 298.15, "time_s": 3600.0, "threshold": 0.01, **(kinetics or {})}
    if staged and (schedule != "async" or not kin.get("free_energy")):
        raise ValueError("procedure='staged' needs schedule='async' and free-energy kinetics "
                         "(kinetics={'free_energy': True}): its gates are on the kinetics' free energies.")
    # kinetics on free energies (kin["free_energy"]): thermal corrections from the engine's own Hessians
    free = None
    if kin.get("free_energy"):
        from mepd.discovery.free_energy import FreeEnergies

        free = FreeEnergies(engine, kin["temperature"], kin.get("standard_state", "1M"), workers)
    if getattr(connect, "ices", False):
        # each TS job computes its TS's thermal correction in its worker (free-energy gate, below)
        connect.free = free
    # higher-level single points that steer the kinetics (steer_engine): E_high - E_low per geometry (Hartree)
    steer_delta: dict = {}
    steer_saved = None
    steer_pool = [None]   # the spawned process a GPU steering level runs in
    if steer_engine is not None:
        from mepd.discovery.energy_refine import _level, _Saved

        steer_saved = _Saved(steer_save_dir, f"{_level(engine)} -> {_level(steer_engine)}")
    loose_fmax = float(proposal_fmax) if proposal_fmax and _takes_fmax(engine) else None
    from mepd.discovery.generators import get_generator, is_named
    from mepd.discovery.generators import propose as propose_products

    if products_file is None and is_named(generator):
        get_generator(generator).check()   # fail before any energy is computed
    # Every barrier and relative energy is measured from minima at this level,
    # so the seed must be one too: a SMILES embedding or a structure from
    # another level is not (and would give too-low, even negative, barriers).
    saved = None
    fingerprint = _state_fingerprint(engine, steer_engine, steer, kin, access_cutoff_kcal, generator,
                                     generator_options, products_file) if state_file is not None else None
    if fingerprint is not None and schedule != "rounds":
        fingerprint["schedule"] = schedule
    if fingerprint is not None and staged:
        fingerprint["procedure"] = procedure
    if fingerprint is not None and split_mode != "populated":
        fingerprint["split_intermediates"] = split_mode
    if fingerprint is not None and band_filter:
        fingerprint["leg_filter"] = leg_filter
    if fingerprint is not None and scout_order:
        fingerprint["leg_order"] = leg_order
    if fingerprint is not None and explore_legs:
        fingerprint["leg_explore"] = explore_legs
    if fingerprint is not None and keep_lower_ts:
        fingerprint["keep_lower_ts"] = True
    if fingerprint is not None and ladder:
        fingerprint["close_rungs"] = list(ladder)
    if fingerprint is not None and retry_neb:
        fingerprint["channels_retry"] = channels_retry
    known_runs = list((known or {}).get("runs") or [])
    if fingerprint is not None and known:   # a resume must be given the same earlier runs, unchanged
        from mepd.discovery.known import fingerprint as known_fingerprint

        fingerprint["known"] = known_fingerprint([kr.folder for kr in known_runs]
                                                 + [k["folder"] for k in known.get("skipped") or []])
    if resume:
        saved = _load_state(state_file, fingerprint)
        seed = saved["result"].species[0].node.copy()
        minimize_seed = False
    seed = seed.copy()

    def _known_seed(node):
        """The seed as a species of a known run, in the seed's atom order with that run's energy; None if it is
        none of theirs."""
        from mepd.discovery.known import atom_order, reordered

        for kr in known_runs:
            for j, s in enumerate(kr.species):
                other = StructureNode(structure=s.model_copy(update={"charge": node.structure.charge,
                                                                     "multiplicity": node.structure.multiplicity}))
                if kr.charge_mult not in (None, (int(node.structure.charge), int(node.structure.multiplicity))) \
                        or not _connectivity_matches(node, other):
                    continue
                order = atom_order(node, other)
                if order is not None:
                    out = StructureNode(structure=reordered(other.structure, order))
                    out._cached_energy = float(kr.summary["species"][j]["energy"])
                    _emit(on_event, "known", message=f"the seed is species {j} of known run {kr.folder}: its "
                                                     "structure and energy are taken")
                    return out
        return None

    from_known = _known_seed(seed) if known_runs and saved is None else None
    if from_known is not None:
        seed, minimize_seed = from_known, False
    if minimize_seed:
        opt = _optimize(engine, [StructureNode(structure=seed.structure)], maxiter, None)[0]
        if isinstance(opt, Exception):
            raise RuntimeError(f"Could not minimize the seed at this level of theory: {type(opt).__name__}: {opt}")
        if validate_minima is not None:
            from mepd.elementarystep import validate_minimum_with_rescue

            opt, record = validate_minimum_with_rescue(
                opt, engine, frequency_cutoff=float(validate_minima.get("frequency_cutoff", -20.0)),
                rescue_displacement=float(validate_minima.get("rescue_displacement", 0.3)), label="seed")
            if not record["is_minimum"]:
                raise RuntimeError(f"The seed is not a minimum at this level of theory: {record.get('validation')}")
        seed = _known_seed(opt) if known_runs else None
        seed = seed if seed is not None else opt
    elif seed._cached_energy is None:
        engine.compute_energies([seed])
    e0 = float(seed.energy)
    view = _View(_qmmm_region(engine, seed))
    symbols = view.symbols(seed)
    charge, mult = view.charge_mult(seed)
    result = ExpansionResult(species=[Species(seed, lewis_smiles(symbols, view.edges(seed), charge, mult,
                                                                 allow_radicals=True, allow_zwitterions=True) or "", 0)])
    if saved is not None:
        result = saved["result"]
    live = _LiveReactions(seed, e0, workers=workers)

    def _adopt_if_lower(k: int, node, loose: bool = False) -> None:
        """Keep the lowest conformer found as species k's reference."""
        if float(node.energy) < float(result.species[k].node.energy):
            result.species[k].node = node.copy()
            result.species[k].rel_energy_kcal = (float(node.energy) - e0) * HARTREE_TO_KCAL_PER_MOL
            result.species[k].loose = loose

    def _tighten(indices) -> None:
        """Minimize the loosely minimized species among `indices` to the
        engine's own threshold (their Hessians need a true minimum). One that
        changes connectivity on the way keeps its loose geometry (said)."""
        todo = [k for k in indices if result.species[k].loose]
        if not todo:
            return
        _phase("tighten", species=len(todo))
        opts = _optimize(engine, [StructureNode(structure=result.species[k].node.structure) for k in todo],
                         maxiter, None)
        for k, opt in zip(todo, opts):
            sp = result.species[k]
            sp.loose = False
            if isinstance(opt, Exception) or not _connectivity_matches(opt, sp.node):
                why = f"{type(opt).__name__}: {opt}" if isinstance(opt, Exception) else "its connectivity changed"
                _emit(on_event, "warning", message=f"species {k}: tight minimization not used ({why}); "
                                                   "its loosely minimized geometry is kept")
                continue
            sp.node = opt.copy()
            sp.rel_energy_kcal = (float(opt.energy) - e0) * HARTREE_TO_KCAL_PER_MOL

    def _classify(p, guess, opt, record) -> ProposedEdge:
        intended = _connectivity_matches(opt, guess) if p.broken or p.formed else None
        match = next((k for k, s in enumerate(result.species) if _connectivity_matches(opt, s.node)), None)
        if match is not None:
            _adopt_if_lower(match, opt, loose=loose_fmax is not None)
            return ProposedEdge(p.source, p, "reverted" if match == p.source else "known_species", match, intended)
        if len(result.species) >= max_species:
            return ProposedEdge(p.source, p, "failed", error="max_species reached")
        rel = (float(opt.energy) - e0) * HARTREE_TO_KCAL_PER_MOL
        smi = lewis_smiles(symbols, view.edges(opt), charge, mult, allow_radicals=True, allow_zwitterions=True) or ""
        result.species.append(Species(opt.copy(), smi, rnd, rel, record, loose=loose_fmax is not None))
        idx = len(result.species) - 1
        _emit(on_event, "species_found", index=idx, smiles=smi, rel_energy_kcal=rel, round=rnd)
        return ProposedEdge(p.source, p, "new_species", idx, intended)

    premin: dict = {}   # id(IRC end) -> its minimum, from _minimize_ends

    def _minimize_ends(nodes) -> None:
        """Minimize IRC ends all at once (the engine's parallelism), for _species_for to use."""
        todo = list({id(n): n for n in nodes if n is not None and id(n) not in premin}.values())
        if len(todo) > 1:
            for n, opt in zip(todo, _optimize(engine, [StructureNode(structure=n.structure) for n in todo],
                                              maxiter, None)):
                premin[id(n)] = (n, opt)

    def _species_for(node) -> tuple[int, bool]:
        """The species an IRC end is. The end is minimized first (an IRC stops
        short of the minimum). If it is a known species in a lower conformer
        than the one on record, that conformer becomes the species' reference
        (barriers are measured from the lowest conformer found); otherwise
        it joins the network as an intermediate."""
        hit = premin.pop(id(node), None)
        opt = hit[1] if hit is not None and hit[0] is node else \
            _optimize(engine, [StructureNode(structure=node.structure)], maxiter, None)[0]
        if isinstance(opt, Exception):
            return -1, False
        node = opt
        match = next((k for k, s in enumerate(result.species) if _connectivity_matches(node, s.node)), None)
        if match is not None:
            _adopt_if_lower(match, node)
            return match, False
        if len(result.species) >= max_species:
            return -1, False
        rel = (float(node.energy) - e0) * HARTREE_TO_KCAL_PER_MOL
        smi = lewis_smiles(symbols, view.edges(node), charge, mult, allow_radicals=True, allow_zwitterions=True) or ""
        result.species.append(Species(node.copy(), smi, rnd, rel))
        _emit(on_event, "species_found", index=len(result.species) - 1, smiles=smi, rel_energy_kcal=rel, round=rnd)
        return len(result.species) - 1, True

    def _new_pairs(round_edges: list[ProposedEdge], max_rel_kcal: Optional[float] = None) -> list:
        pairs = []
        for e in round_edges:
            if e.target is not None and e.target != e.source:
                if max_rel_kcal is not None and staged:
                    within, value, basis, limit = _species_gated(e.target)
                    if not within:
                        e.not_searched = {"reason": "product_above_cutoff", "energy_used": GATE_ENERGY[basis],
                                          "value_kcal": value, "cutoff_kcal": limit,
                                          **({"provisional": True} if basis == "electronic" else {})}
                        continue
                elif max_rel_kcal is not None and result.species[e.target].rel_energy_kcal > max_rel_kcal:
                    e.not_searched = {"reason": "product_above_cutoff",
                                      "energy_used": "electronic, explorer level: the product above the seed",
                                      "value_kcal": result.species[e.target].rel_energy_kcal,
                                      "cutoff_kcal": max_rel_kcal}
                    continue   # no route reaches a product this high within the cutoff
                pair = (e.source, e.target)
                if pair not in connected and pair[::-1] not in connected and pair not in pairs:
                    pairs.append(pair)
        return pairs

    def _connect(pairs: list, search: bool = False) -> None:
        """Verified steps (TS + IRC between two minima) for `pairs`; IRC ends
        that are no known species join the network as intermediates.
        `search`: a path search for every pair, no single-TS shortcut."""
        connected.update(pairs)
        _emit(on_event, "connecting", round=rnd, total=len(pairs))
        # pieces of earlier searches iced until material reaches them go into every call (the queue gates them)
        if not pairs and not getattr(connect, "iced", None):
            return
        # Saved with the state: a run cut off here resumes with the pairs not done yet (_resume_connect).
        pos["inflight"] = {"pairs": [list(p) for p in pairs], "search": bool(search), "done": [],
                           "stage": pos.get("current")}
        _save(force=True)
        if getattr(connect, "end_keywords", False) is None:
            connect.end_keywords = {"coordsys": "cart", "maxiter": int(maxiter)}   # as _optimize's
        if getattr(connect, "live", False):
            # each TS joins the network as it is found; the kinetics of what is found so far decide
            # which pieces of the path searches run (_piece_relevant)
            def found_one(rec):
                _add_found(rec)
                _save()

            def pair_done(pair):
                pos["inflight"]["done"].append(list(pair))
                _save(force=True)

            extra = {"on_pair_done": pair_done} if getattr(connect, "reports_pairs", False) else {}
            if getattr(connect, "ices", False) and free is not None:
                extra["free_cache"] = free._cache
            connect(pairs, [s.node for s in result.species], **({"search": True} if search else {}),
                    on_found=found_one, relevant=_piece_relevant, **extra)
        else:
            for found in connect(pairs, [s.node for s in result.species], **({"search": True} if search else {})):
                _add_found(found)
        pos["inflight"] = None
        if getattr(connect, "ices", False) and result.rounds:
            result.rounds[-1]["iced_pieces"] = len(connect.iced)
        _save(force=True)

    # label -> (a, b, highest path image, its file) of a path-search piece whose TS still awaits its IRC
    peak_fallback: dict = {}
    # species pairs whose TS failed its IRC check: channel sampling for them even before material gets there
    sample_more: set = set()
    # species pairs a generator proposed: each gets channel sampling once its source is populated, whatever
    # its single TS found
    proposed_pairs: set = set()

    def _left(label, a, b, reason, **why) -> None:
        """Recording only: a TS found that is no step of the network, or stops being one (summary.json's
        steps_removed, and the event log as it happens)."""
        from mepd.network_aware import log_event

        rec = {"t": _now(), "label": label, "a": a, "b": b, "reason": reason, **why}
        result.__dict__.setdefault("steps_removed", []).append(rec)
        log_event({"event": "step_removed", **{k: v for k, v in rec.items() if k != "t"}})

    def _add_found(found) -> None:
        """One TS found: its ends as species (an IRC end no known species is a new intermediate), the step."""
        from mepd.discovery.kinetics import Step

        if "pair" in found:   # a TS between two known species (fast connect): no ends to identify
            (a, new_a), (b, new_b) = (int(found["pair"][0]), False), (int(found["pair"][1]), False)
        else:
            for node, opt in zip((found["start"], found["end"]), found.get("ends") or ()):
                premin[id(node)] = (node, opt)     # minimized by the job that found the TS
            _minimize_ends([found["start"], found["end"]])
            (a, new_a), (b, new_b) = _species_for(found["start"]), _species_for(found["end"])
        for idx, new, parent in ((a, new_a, b), (b, new_b, a)):
            if new and live.enabled:  # an intermediate the IRC found: tell the live view
                live._event(ProposedEdge(parent, Proposal(parent, (), (), result.species[idx].smiles),
                                         "new_species", idx, None), result.species)
        if a == b or a < 0 or b < 0:
            _left(found.get("label", ""), a, b, "end_not_a_species" if a < 0 or b < 0 else "ends_one_species")
            return
        if found.get("peak") is not None and found.get("label"):
            peak_fallback[found["label"]] = (a, b, found["peak"], found["files"]["peak"])
        ts_e = float(found["ts"].energy)
        # Two path searches can find the same TS; counting it twice would
        # double that channel's rate. Distinct TSs between the same pair
        # stay (parallel channels).
        fp = (found.get("files") or {}).get("ts")      # (its file: it says what the TS was optimized on)
        new = _open_structure(fp) if free is not None and fp and Path(fp).exists() else found["ts"].structure
        twin = next((st for st in result.steps if {st.a, st.b} == {a, b} and _same_ts(st, ts_e, new)), None)
        if twin is not None:
            _left(found.get("label", ""), a, b, "same_ts", of=twin.label)
            return
        # A path's highest image (no TS found) only bounds a barrier: a pair keeps one, and only while it
        # lies under every other step of the pair (a lower step makes the bound say nothing).
        same = [n for n, st in enumerate(result.steps) if {st.a, st.b} == {a, b}]
        if (found.get("files") or {}).get("ts_kind") == "path_peak":
            if any(result.steps[n].ts_energy <= ts_e for n in same):
                _left(found.get("label", ""), a, b, "path_peak_not_lowest",
                      placeholder_reason=found.get("placeholder_reason"))
                return
            drop = {n for n in same if result.steps[n].files.get("ts_kind") == "path_peak"}
        else:
            drop = {n for n in same if result.steps[n].files.get("ts_kind") == "path_peak"
                    and result.steps[n].ts_energy >= ts_e}
        if drop:
            for n in sorted(drop):
                _left(result.steps[n].label, result.steps[n].a, result.steps[n].b, "path_peak_superseded",
                      by=found.get("label", ""))
            result.steps[:] = [st for n, st in enumerate(result.steps) if n not in drop]
        result.steps.append(Step(a, b, ts_e, found.get("label", ""), dict(found.get("files") or {})))
        result.steps[-1].rec.update(t_found=_now(), **({"placeholder_reason": found["placeholder_reason"]}
                                                       if found.get("placeholder_reason") else {}))
        if live.enabled:   # the web graph fills that edge in (barrier, TS, IRC) as it happens
            from mepd.discovery.kinetics import negative_barrier_warning, raw_barriers

            # The raw barriers -- a negative one is shown and flagged, never hidden; the finished
            # run's summary replaces these if a species' energy drops later.
            fwd, rev = raw_barriers([result.steps[-1]], [float(s.node.energy) for s in result.species])[0]
            live._progress.append_live_event({
                "event": "step", "a": a, "b": b, "label": found.get("label", ""), "ts_energy": ts_e,
                "barrier_kcal": [fwd, rev],
                "warning": negative_barrier_warning(found.get("label", ""), a, b, fwd, rev,
                                                    result.steps[-1].files.get("verified") is not False),
                **({"known": True} if (found.get("files") or {}).get("known") else {})})

    def _same_ts(st, ts_e: float, ts_structure) -> bool:
        """Whether step `st`'s TS is this one (`ts_e`, Hartree; its Structure): the same energy (0.1 kcal/mol)
        and geometry (superimposable by a proper rotation and a permutation of identical atoms, so a mirror
        image -- the twin TS -- or another conformer's TS is another channel); energy alone when a geometry
        is missing or undecided. A TS optimized on the whole box and one optimized on a subsystem of it (their
        files say: free_energy.optimized_on) are two, however alike: they count as different molecules."""
        from mepd.discovery.free_energy import optimized_on
        from mepd.discovery.mirror import _angstrom, superimposable

        if abs(st.ts_energy - ts_e) * HARTREE_TO_KCAL_PER_MOL >= 0.1:
            return False
        other = _ts_structure(st)
        if other is None or ts_structure is None or list(map(str, other.symbols)) != list(map(str, ts_structure.symbols)):
            return True
        on = optimized_on(other), optimized_on(ts_structure)
        if free is not None and None not in on and on[0] != on[1]:     # (free energies: where the count matters)
            return False
        return superimposable(list(map(str, other.symbols)), _angstrom(other), _angstrom(ts_structure)) is not False

    live_kin = {"n_steps": -1, "hot": set(), "version": 0}
    # steer="access": the decisions read molecule-level kinetics (mepd.discovery.molecules): what to expand from the
    # molecules' net flux and their encounters' c_max products, the populated boxes from their molecules
    # ... except for a QM/MM system or one under restraints: their engines number the whole system's atoms, so no
    # step is computed on its reacting molecules alone (subsystem) and a protein is no molecule at a concentration
    boxed = getattr(engine, "region", None) is not None or bool(getattr(engine, "restraints", None))
    molecular = steer == "access" and not boxed
    result.kinetics_model = ("molecules" if molecular else "box (QM/MM or restraints)" if steer == "access" and boxed
                             else "box")
    if steer == "access" and boxed:
        _emit(on_event, "warning", message="kinetics: box (QM/MM or restraints): the molecule-level kinetics need "
                                           "steps computed on their reacting molecules alone")
    mol_cache: dict = {}
    settle_hist: list = []   # (time, product shares) of each live kinetics once the seed's proposals are back
    live_steer = [None]   # schedule async: queues a steering single point (the live kinetics are steered too)
    known_end: dict = {}
    # every structure counts with its mirror image (mepd.discovery.mirror): the twin of a chiral TS
    mirror_finder = None
    if kin.get("mirror_images", True):
        from mepd.discovery.mirror import MirrorFinder

        mirror_finder = MirrorFinder(by_record=free is not None)
    mirror_said: set = set()
    split_cache: dict = {}
    # the structures within reach the last free-energy view had no thermal correction for (_explorer_view)
    free_gaps: list = []
    free_said: set = set()
    # recording only: what the latest energy view (_explorer_view, _free_energy_view) decided and from which terms
    # (the gate's energies, reach, open steps, thermal corrections, steering shifts), for _final_record
    view_rec: dict = {}
    steer_why: dict = {}     # steering single point key -> why it failed
    last_view: list = []     # the recorded kinetics' inputs (_kinetics_record), for _final_record

    def _mirror_of():
        """Each species' mirror image in the network (-1: not found), or None without mirror images."""
        return None if mirror_finder is None else mirror_finder.species_mirrors([s.node for s in result.species])

    def _simulate(steps, energies, free_basis: bool = False):
        """The kinetics of the network found so far (`steps`/`energies`: one
        energy view of result.steps/result.species), every structure counted
        with its mirror image; `free_basis`: the species count as the
        molecules the free energies split them into."""
        from mepd.discovery.kinetics import simulate

        n = len(result.species)
        if mirror_finder is None or not steps:
            k = simulate(n, steps, energies, temperature=kin["temperature"], time_s=kin["time_s"])
            k.extended = (list(steps), list(energies), None)
            return k

        def parts(structure):
            from mepd.discovery.mirror import _key

            key = _key(structure)
            if key not in split_cache:
                split_cache[key] = [g for g, _, _ in free.parts(structure, False)]
            return split_cache[key]

        mirrors = mirror_finder([s.node for s in result.species], result.steps,
                                [_ts_structure(st) for st in result.steps],
                                parts if free_basis and free is not None else None)
        for msg in mirrors.undecided:
            if msg not in mirror_said:
                mirror_said.add(msg)
                _emit(on_event, "warning", message=f"mirror images: {msg}")
        n_all, all_steps, all_energies = mirrors.extend(steps, energies, kin["temperature"])
        k = simulate(n_all, all_steps, all_energies, temperature=kin["temperature"], time_s=kin["time_s"])
        k.n_found, k.mirrors = n, mirrors.record()
        k.extended = (all_steps, all_energies, k.mirrors)   # what the molecule view reads (_molecule_view)
        return k

    def _mol_parts(i):
        """Species i's molecules (molecules.molecule_parts), kept per node (a lower conformer adopted is a new one)."""
        from mepd.discovery.molecules import molecule_parts

        node = result.species[i].node
        hit = mol_cache.get(i)
        if hit is None or hit[0] is not node:
            from mepd.discovery.molecules import bonds_of

            hit = mol_cache[i] = (node, molecule_parts(node.structure), bonds_of(node.structure))
        return hit[1]

    def _mol_bonds(i):
        _mol_parts(i)
        return mol_cache[i][2]

    def _molecule_view(k):
        """(molecule network, its kinetics) of box kinetics `k` (_simulate): the steps read as reactions of the
        molecules they change, at real concentrations (mepd.discovery.molecules). The seed's molecules start at
        kin["concentration"] each (the standard state's units) per copy of the given system (kin["copies"])."""
        from mepd.discovery import molecules as M

        if live_kin.get("view", (None,))[0] is k:      # one build per box kinetics
            return live_kin["view"][1]
        all_steps, all_energies, rec = k.extended
        rec = rec or {}

        def ts_info(m):
            from mepd.discovery.free_energy import optimized_on

            st = result.steps[m]
            fp = (st.files or {}).get("ts")
            ts = _ts_structure(st)
            on = optimized_on(ts) if ts is not None and free is not None else None
            if on is not None:     # computed on a subsystem, as its file says
                has_ends = len(on) < len(ts.symbols)
            else:                  # a file without the record: an ends file stood for a subsystem's TS
                has_ends = bool(fp) and Path(fp).with_name(f"{Path(fp).stem}_ends.xyz").exists()
            return ts, has_ends, (st.files or {}).get("verified") is not False

        net = M.build(len(result.species), _mol_parts, _mol_bonds, all_steps, all_energies,
                      [v["mirror_of"] for v in rec.get("virtual_species", [])],
                      [t["step"] for t in rec.get("added_twins", [])], rec.get("found_twins", []), ts_info)
        c0 = net.c0(float(kin.get("concentration", 1.0)), int(kin.get("copies", 1)))
        view = net, M.simulate(net, c0, kin["temperature"], kin["time_s"])
        live_kin["view"] = (k, view)
        if net.fit.get("fallback") and not live_kin.get("fit_warned"):
            live_kin["fit_warned"] = True
            _emit(on_event, "warning", message=f"molecule free energies: {net.fit['fallback']} (said once; "
                                               "kinetics.molecules.fit records each time)")
        return view

    def _live_hot(final: bool = False) -> set:
        """The species populated (max concentration or flux >= threshold) in the kinetics of the network
        found so far (free energies at the explorer's level when the kinetics use them -- each TS's thermal
        correction comes from the job that found it -- else electronic; recomputed whenever a step was
        added). `live_kin["load"]`: each one's larger of the two, to rank them."""
        import time

        # The kinetics of 400 species take ~5 s (mirror images included), and the connector waits for this
        # answer before it starts its next job: refreshed when steps were added, but at most once in three
        # times as long as the last refresh took (always for the final say), so the workers keep running.
        stale = (len(result.steps), live_kin["version"]) != live_kin["n_steps"]
        if stale and (final or time.monotonic() - live_kin.get("at", 0.0) >= 3.0 * live_kin.get("took", 0.0)):
            t0 = time.monotonic()
            energies = [float(s.node.energy) for s in result.species]
            tau = float(kin["threshold"])

            def solve():
                g, steps, basis = (_free_energy_view(energies, live_steer[0]) if live_steer[0] is not None
                                   else _explorer_view(energies))
                k = _simulate(steps, g, basis.startswith("free"))
                live_kin["k"] = k
                if molecular:
                    _molecule_decisions(k, tau)
                else:
                    live_kin["hot"] = {0} | {i for i in range(len(result.species))
                                             if k.max_concentration[i] >= tau or k.flux[i] >= tau}
                    live_kin["load"] = {i: max(k.max_concentration[i], k.flux[i]) for i in range(len(result.species))}
                return k, steps, basis

            k, steps, basis = solve()
            if staged and _window_moved():
                # the deciding window was read on the populated set of the kinetics before: once more, on this one
                k, steps, basis = solve()
            _stamp_opened(steps, live_kin["molecules"][0] if molecular else None)
            _show_kinetics(k, basis)
            if schedule == "async" and 0 in expanded:
                if molecular:     # the answer the settle rule watches: the molecules' (keys, not box indices)
                    net, mk = live_kin["molecules"]
                    seed_keys = {net.names[i] for i in net.seed}
                    made = {key: float(c) for key, c in zip(net.names, mk.final) if key not in seed_keys}
                    tot = sum(made.values())
                    settle_hist.append((time.monotonic(), {key: c / tot for key, c in made.items()
                                                           if tot > 0 and c / tot >= SETTLE_SHARE / 10}))
                else:
                    settle_hist.append((time.monotonic(),
                                        _product_shares(k.final_concentration, len(result.species))))
            live_kin["n_steps"] = (len(result.steps), live_kin["version"])
            live_kin["at"], live_kin["took"] = time.monotonic(), time.monotonic() - t0
        return live_kin["hot"]

    def _stamp_opened(steps, net=None) -> None:
        """Recording only: when each step first took part in a kinetics, live or recorded (rec["t_opened"]): open
        in the box kinetics (`steps`: an energy view of result.steps) and, with a molecule network, a reaction of
        it."""
        used = None if net is None else {x["step"] for x in net.reactions}
        now = _now()
        for m, (st, k) in enumerate(zip(result.steps, steps)):
            if not k.files.get("closed") and (used is None or m in used):
                _rec(st).setdefault("t_opened", now)

    def _molecule_decisions(k, tau: float) -> None:
        """live_kin from the molecule view of box kinetics `k`: "hot", the boxes whose molecules all hold material
        (what IRC checks, waiting path pieces and steering serve), the seed and not its conformers; "items", what to probe -- each molecule whose net
        flux and each pair whose c_max product reach tau x conversion (molecules.expansion), with the boxes that
        hold it, first found first (a reactor run from one of them probes it: its molecules meet there)."""
        from mepd.discovery import molecules as M

        net, mk = _molecule_view(k)
        idx = {key: i for i, key in enumerate(net.names)}
        pop = M.populated(net, mk, tau)
        parts = [_mol_parts(i) for i in range(len(result.species))]
        seed = sorted(key for _, key in parts[0])
        # (another box of the seed's own molecules -- a conformer of the seed -- holds nothing the seed doesn't)
        live_kin["hot"] = {0} | {i for i, p in enumerate(parts)
                                 if all(idx.get(key) in pop for _, key in p) and sorted(key for _, key in p) != seed}
        want = M.expansion(net, mk, tau)
        items = [((m,), v) for m, v in want["molecules"].items()] + [(pair, v) for pair, v in want["pairs"].items()]
        index = M.box_index(parts)
        live_kin["items"] = [(item, v, M.boxes_holding(parts, item, net.names, index)) for item, v in items]
        live_kin["molecules"] = (net, mk)
        live_kin["hot_of"] = k
        live_kin["mol_live"] = _molecule_record(net, mk, pop)

    def _molecule_record(net, mk, pop=None) -> dict:
        """The molecule network and its kinetics as summary.json (rounds[-1].kinetics.molecules) and the live
        kinetics (live/kinetics.json: "molecules") carry them: enough to solve it again (benchmarks/score.py)."""
        conc, copies = float(kin.get("concentration", 1.0)), int(kin.get("copies", 1))
        return {**net.record(), "concentration": conc, "copies": copies, "temperature_K": float(kin["temperature"]),
                "time_s": float(kin["time_s"]), "standard_state": kin.get("standard_state", "1M"),
                "c0": [float(x) for x in net.c0(conc, copies)], "final": [float(x) for x in mk.final],
                "max": [float(x) for x in mk.c_max], "net_flux": [float(x) for x in mk.net_flux],
                "conversion": float(mk.conversion), **({"populated": sorted(pop)} if pop is not None else {})}

    def _populated_boxes(k, tau: float) -> set:
        """The boxes the molecule view of box kinetics `k` populates (_molecule_decisions' "hot"), the seed's."""
        if live_kin.get("hot_of") is not k:
            _molecule_decisions(k, tau)
        return set(live_kin["hot"])

    def _show_kinetics(k, basis: str) -> None:
        """The live kinetics as the web's live view shows them: each species' population, which ones are
        populated (they decide what runs next) and expanded, and what energies they rest on."""
        from mepd.progress import write_live_state

        tau = float(kin["threshold"])
        write_live_state("kinetics", "kinetics", {
            "basis": basis, "threshold": tau, "steps": len(result.steps),
            "steered": sum(v is not None for v in steer_delta.values()),
            "species": [{"index": i, "smiles": sp.smiles, "rel_kcal": sp.rel_energy_kcal,
                         "max_concentration": float(k.max_concentration[i]), "flux": float(k.flux[i]),
                         "final": float(k.final_concentration[i]), "expanded": i in expanded,
                         "populated": (i in live_kin["hot"]) if molecular
                         else (i == 0 or k.max_concentration[i] >= tau or k.flux[i] >= tau)}
                        for i, sp in enumerate(result.species)],
            **({"molecules": live_kin["mol_live"]} if molecular and "mol_live" in live_kin else {})})

    def _piece_relevant(chain, final: bool = False):
        """Run a waiting piece of a path search only if material reaches one of its ends: a known species
        the live kinetics populate (_live_hot). split_intermediates connected/optimistic: the leg gate instead
        (`_piece_reachable`)."""
        if split_mode != "populated":
            return _piece_reachable(chain)
        hot = _live_hot(final)
        for node in (chain[0], chain[-1]):
            idx = _end_species(node)
            if idx is not None and idx in hot:
                return True
        return None

    def _end_species(node) -> Optional[int]:
        """The known species a path-search piece's end is, or None."""
        # (the species it is, or None and how many species it was compared with): asked for every waiting
        # piece each time a job ends, an end that is no species yet is compared only with the new ones
        held, idx, checked = known_end.get(id(node), (None, None, 0))
        if held is not node:   # (kept alive with its entry: an id is only unique while its object lives)
            idx, checked = None, 0
        if idx is None and checked < len(result.species):
            idx = next((i for i in range(checked, len(result.species))
                        if _connectivity_matches(node, result.species[i].node)), None)
            known_end[id(node)] = (node, idx, len(result.species))
        return idx

    def _piece_reachable(chain):
        """split_intermediates connected/optimistic: a waiting piece runs when one end is a known species that
        passes `_within_bound` and neither end lies above the cutoff (an end above it can only be reached over a TS
        higher still); connected: and the route continued over the higher end keeps its span within the cutoff.
        An end with no energy yet is not held against it."""
        ends = [(node, _end_species(node)) for node in (chain[0], chain[-1])]
        if not any(idx is not None and _within_bound(idx, _cut_kcal()) for _, idx in ends):
            return None
        if split_mode == "connected":
            rel = [((float(result.species[i].node.energy) if i is not None else getattr(n, "_cached_energy", None)))
                   for n, i in ends]
            rel = [None if x is None else (float(x) - e0) * HARTREE_TO_KCAL_PER_MOL for x in rel]
            if all(x is not None for x in rel) and not any(
                    i is not None and i in _connected(_cut_kcal()) and _via_ok(i, rel[1 - j], max(rel), _cut_kcal())
                    for j, (_, i) in enumerate(ends)):
                return None
        for node, idx in ends:
            e = result.species[idx].node.energy if idx is not None else getattr(node, "_cached_energy", None)
            if e is not None and (float(e) - e0) * HARTREE_TO_KCAL_PER_MOL > _cut_kcal():
                return None
        return True

    def _left_out_unverified(k_steps) -> tuple:
        """The kinetics' steps (`k_steps`, result.steps' order) with every step no IRC checked closed (TS + 1 Hartree,
        as steps out of reach are) and marked so in its files ("left_out_of_final_kinetics"), and the steps only those
        reached from the seed (directly or through a mirror image) closed too: (steps, indices of the latter)."""
        from mepd.discovery.kinetics import Step

        def close(k):
            return Step(k.a, k.b, k.ts_energy + 1.0, k.label, {**k.files, "closed": True})

        k_steps = list(k_steps)    # (the views may hand back result.steps itself)
        for m, st in enumerate(result.steps):
            if st.files.get("verified") is False:
                st.files["left_out_of_final_kinetics"] = UNVERIFIED_LEFT_OUT
                if not k_steps[m].files.get("closed"):
                    k_steps[m] = close(k_steps[m])
        mirror, adj = _mirror_of(), {}
        for k in k_steps:
            if not k.files.get("closed"):
                adj.setdefault(k.a, set()).add(k.b)
                adj.setdefault(k.b, set()).add(k.a)
        reach, todo = {0}, [0]
        while todo:
            u = todo.pop()
            for v in adj.get(u, set()) | ({mirror[u]} if mirror is not None and u < len(mirror) and mirror[u] >= 0
                                         else set()):
                if v not in reach:
                    reach.add(v)
                    todo.append(v)
        beyond = [m for m, k in enumerate(k_steps) if not k.files.get("closed") and k.a not in reach]
        for m in beyond:
            k_steps[m] = close(k_steps[m])
        return k_steps, beyond

    def _kinetics_record(pairs: list, verified_only: bool = False):
        """The recorded kinetics. `verified_only`: the steps no IRC checked are left out (_left_out_unverified); they
        stay in the network."""
        from mepd.discovery.kinetics import negative_barrier_warnings

        for again in (staged and molecular, False):
            energies = [float(s.node.energy) for s in result.species]
            k_energies, k_steps, basis = _free_energy_view(energies)
            beyond = []
            if verified_only:
                k_steps, beyond = _left_out_unverified(k_steps)
                left = [m for m, st in enumerate(result.steps) if "left_out_of_final_kinetics" in st.files]
                if left:
                    basis += f"; {len(left)} step(s) no IRC checked left out" + (
                        f", {len(beyond)} only they reached closed" if beyond else "")
            energies = [float(s.node.energy) for s in result.species]   # tightened species
            kinetic = _simulate(k_steps, k_energies, basis.startswith("free"))
            if not again:
                break
            _molecule_decisions(kinetic, float(kin["threshold"]))   # staged: the window on these kinetics' populated set
            if not _window_moved():
                break
        # a step closed out of reach has no barrier of its own (its TS + 1 Hartree only stops its rate)
        kinetic.barriers_kcal = [None if m < len(k_steps) and k_steps[m].files.get("closed") else b
                                 for m, b in enumerate(kinetic.barriers_kcal)]
        result.kinetics = kinetic
        warnings = negative_barrier_warnings(result.steps, energies)
        for w in warnings:
            _emit(on_event, "warning", message=w)
        result.rounds[-1]["kinetics"] = {
            "connected_pairs": [list(p) for p in pairs], "verified_steps": len(result.steps),
            "flux": kinetic.flux, "max_concentration": kinetic.max_concentration,
            "final_concentration": kinetic.final_concentration, "warnings": warnings, "energies": basis,
            # what the rates rest on, as used ("free" or "electronic"), and the structures within reach that
            # had no thermal correction (why, and how many steps that closed)
            "energy_basis": "free" if basis.startswith("free") else "electronic",
            **({"free_energy_gaps": [dict(g) for g in free_gaps]} if free is not None else {}),
            **({"mirror_images": kinetic.mirrors} if kinetic.mirrors is not None else {})}
        if molecular:
            # the answer at molecule level: the network read as reactions between molecules, mass action from the
            # seed's molecules (the box arrays above stay for the views that read them)
            net, mk = _molecule_view(kinetic)
            result.rounds[-1]["kinetics"]["molecules"] = _molecule_record(net, mk)
        _stamp_opened(k_steps, net if molecular else None)
        last_view[:] = [(list(k_steps), kinetic, list(beyond), dict(view_rec), [dict(g) for g in free_gaps],
                         verified_only, net if molecular else None)]
        return kinetic

    def _ts_structure(st):
        fp = (st.files or {}).get("ts")
        if not fp or not Path(fp).exists():
            return None
        ref = result.species[0].node.structure
        return _open_structure(fp).model_copy(update={"charge": ref.charge, "multiplicity": ref.multiplicity})

    def _ts_ends(st):
        """Step `st`'s two ends in its TS's atom order (free_energy.step_ends)."""
        from mepd.discovery.free_energy import step_ends

        return step_ends(st.files or {}, (result.species[st.a].node.structure, result.species[st.b].node.structure))

    def _steer_key(s, is_ts: bool, ends) -> str:
        """A steering single point's cache key: the geometry (to 1e-4 Bohr), and a TS's spectators apart when the
        free energies count them so (keys saved before kept theirs)."""
        import hashlib

        from mepd.discovery.free_energy import FreeEnergies

        # apart on electronic energies too: a subsystem TS was computed without its spectators
        groups = (free or FreeEnergies(engine, kin["temperature"], kin.get("standard_state", "1M"),
                                       by_record=False))._groups(s, is_ts, ends)
        xyz = np.round(np.asarray(s.geometry, dtype=float), 4) + 0.0
        return hashlib.sha1(repr((list(map(str, s.symbols)), xyz.tolist(), int(s.charge), int(s.multiplicity),
                                  is_ts) + ((groups,) if groups and len(groups) > 1 else ())).encode()).hexdigest()[:24]

    def _steer_shifts(structs: list, queue=None) -> list:
        """E_high - E_low (Hartree) of each (structure, is_ts, a TS's step's ends or None), the molecules of a
        species -- a TS's spectators -- apart when the free energies count them so; None where a single point
        failed. `queue(key, item)`: the missing single points are handed to it (jobs of the async queue) and are
        None until they come back."""
        from mepd.cli_common import _fork_map
        from mepd.discovery.energy_refine import Item, _fragments, _single_point
        from mepd.discovery.free_energy import FreeEnergies

        splitter = free or FreeEnergies(engine, kin["temperature"], kin.get("standard_state", "1M"), by_record=False)
        keys = []
        todo: dict = {}
        for s, is_ts, ends in structs:
            # a TS with spectators apart is another item than the TS whole
            key = _steer_key(s, is_ts, ends)
            keys.append(key)
            if key in steer_delta or key in todo:
                continue
            done = steer_saved.get("single_points", key)
            if done is not None:
                steer_delta[key] = done["delta_kcal"] / HARTREE_TO_KCAL_PER_MOL
                continue
            parts = [s] if free is None and not is_ts else _fragments(s, splitter.parts(s, is_ts, ends))
            todo[key] = Item("ts" if is_ts else "species", 0, s, parts)
        view_rec["steer_keys"] = keys
        if todo and queue is not None:
            for key, item in todo.items():
                queue(key, item)
            return [steer_delta.get(k) for k in keys]
        if todo:
            _emit(on_event, "steer_single_points", round=rnd, total=len(todo))
            at_once = max(1, int(workers) // max(1, int(getattr(steer_engine, "threads", 1) or 1)))

            def one(item):
                try:
                    return _single_point(item, engine, steer_engine)
                except Exception as exc:
                    return f"{type(exc).__name__}: {exc}"

            if getattr(steer_engine, "holds_torch_model", False):
                # a GPU model: loaded once in a spawned process of its own, so this one never initialises CUDA
                # (it could no longer fork its workers) and no worker loads a copy of the model
                if steer_pool[0] is None:
                    import multiprocessing
                    from concurrent.futures import ProcessPoolExecutor

                    steer_pool[0] = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                                        initializer=_steer_init, initargs=(engine, steer_engine))
                done = list(steer_pool[0].map(_steer_point, todo.values()))
            else:
                done = _fork_map(one, list(todo.values()), at_once)
            for key, r in zip(todo, done):
                if isinstance(r, str):
                    _emit(on_event, "warning", message=f"steering single point failed ({r}): explorer energy used")
                    steer_delta[key] = None
                    steer_why[key] = r
                    continue
                steer_saved.put("single_points", key, r)
                steer_delta[key] = r["delta_kcal"] / HARTREE_TO_KCAL_PER_MOL
        return [steer_delta[k] for k in keys]

    def _free_energy_view(energies, queue=None):
        """(species energies, steps, basis) for the kinetics: the explorer's
        (_explorer_view), moved by the steering level's single points when
        there is one (`queue`: see _steer_shifts)."""
        from mepd.discovery.kinetics import Step

        g, steps, basis = _explorer_view(energies)
        if steer_engine is None or not result.steps:
            return g, steps, basis
        if staged:
            return _staged_steer_view(g, steps, basis, queue) if view_rec.get("staged") else (g, steps, basis)
        from mepd.discovery.energy_refine import kinetic_reach

        reach, open_steps = kinetic_reach(result.steps, [float(s.node.energy) for s in result.species], e0,
                                          access_cutoff_kcal, _mirror_of())
        sp_idx = sorted(reach)
        ts = {m: _ts_structure(result.steps[m]) for m in open_steps}
        view_rec["steer_no_ts"] = [m for m in open_steps if ts[m] is None]
        open_steps = [m for m in open_steps if ts[m] is not None]
        ends = {m: _ts_ends(result.steps[m]) for m in open_steps}
        d = _steer_shifts([(result.species[k].node.structure, False, None) for k in sp_idx]
                          + [(ts[m], True, ends[m]) for m in open_steps], queue)
        d_sp, d_ts = dict(zip(sp_idx, d[:len(sp_idx)])), dict(zip(open_steps, d[len(sp_idx):]))
        view_rec["steer"] = (sp_idx, open_steps, d, d_sp.get(0) is not None)   # (asked, asked, shifts, used)
        if d_sp.get(0) is None and queue is not None:
            return g, steps, basis     # the seed's single point is still running
        if d_sp.get(0) is None:
            _emit(on_event, "warning", message="the seed's steering single point failed: kinetics at the "
                                               "explorer's level this round")
            return g, steps, basis
        # relative to the seed, on the explorer's scale (the rest of the network keeps the explorer's energies)
        g = [e + (d_sp[k] - d_sp[0] if d_sp.get(k) is not None else 0.0) for k, e in enumerate(g)]
        steps = [Step(st.a, st.b, st.ts_energy + (d_ts[m] - d_sp[0] if d_ts.get(m) is not None else 0.0),
                      st.label, st.files) for m, st in enumerate(steps)]
        n = sum(x is not None for x in d)
        return g, steps, f"{basis}; {type(steer_engine).__name__} single points on {n} of {len(d)} structures"

    def _explorer_view(energies):
        """(species energies, steps, basis) for the kinetics: free energies when asked for, else the electronic
        ones. A structure within reach without a thermal correction (no TS file, a failed Hessian) closes only
        its own steps -- a TS its step, a species every step it is an end of -- so each open barrier is a free
        energy at both ends; recorded in free_gaps (summary: free_energy_gaps) and said once. Only the seed's
        own failure leaves the whole network electronic."""
        from mepd.discovery.kinetics import Step

        free_gaps.clear()
        view_rec.clear()
        if free is None or not result.steps:
            return energies, result.steps, "electronic"
        if staged:
            return _staged_view()
        # Only the part of the network some route reaches within the cutoff gets Hessians: the rest carries
        # no flux. Its steps are closed (TS + 1 Hartree), its species keep their electronic energy.
        from mepd.discovery.energy_refine import kinetic_reach

        reach, open_steps = kinetic_reach(result.steps, energies, e0, access_cutoff_kcal, _mirror_of())
        view_rec["e_gate"] = energies
        _tighten(sorted(reach))   # their Hessians need true minima
        energies = [float(s.node.energy) for s in result.species]
        ts_structs, ts_steps = [], []
        ref = result.species[0].node.structure
        for m in open_steps:
            st = result.steps[m]
            fp = (st.files or {}).get("ts")
            if not fp or not Path(fp).exists():
                free_gaps.append({"kind": "ts", "step": st.label, "a": st.a, "b": st.b, "reason": "no TS geometry file"})
                continue
            ts = _open_structure(fp)
            ts_structs.append(ts.model_copy(update={"charge": ref.charge, "multiplicity": ref.multiplicity}))
            ts_steps.append(m)
        sp_idx = sorted(reach)
        sp_structs = [result.species[k].node.structure for k in sp_idx]
        ts_ends = [_ts_ends(result.steps[m]) for m in ts_steps]
        corr = free.corrections(sp_structs + ts_structs, [False] * len(sp_idx) + [True] * len(ts_structs),
                                [None] * len(sp_idx) + ts_ends,
                                [None] * len(sp_idx) + [result.steps[m].ts_energy for m in ts_steps])
        for note in dict.fromkeys(free.notes):
            _emit(on_event, "warning", message=f"free energies: {note}")
        free.notes.clear()

        def why(s, is_ts, ends):
            v = free._cache.get(free._key(s, is_ts, ends))
            return f"thermal correction failed ({v[:300]})" if isinstance(v, str) else "thermal correction failed"

        sp_corr = {k: c for k, c in zip(sp_idx, corr[:len(sp_idx)]) if c is not None}
        ts_corr = {m: c for m, c in zip(ts_steps, corr[len(sp_idx):]) if c is not None}
        free_gaps.extend({"kind": "species", "index": k, "smiles": result.species[k].smiles,
                          "reason": why(s, False, None)}
                         for k, s, c in zip(sp_idx, sp_structs, corr) if c is None)
        free_gaps.extend({"kind": "ts", "step": result.steps[m].label, "a": result.steps[m].a,
                          "b": result.steps[m].b, "reason": why(s, True, e)}
                         for m, s, e, c in zip(ts_steps, ts_structs, ts_ends, corr[len(sp_idx):]) if c is None)
        for gap in free_gaps:
            said = f"{gap['kind']} {gap.get('step', gap.get('index'))}: {gap['reason']}"
            if said not in free_said:
                free_said.add(said)
                _emit(on_event, "warning", message=f"free energies: no correction for {said}; "
                                                   + ("kinetics on electronic energies" if gap.get("index") == 0
                                                      else "its step(s) closed"))
        if 0 not in sp_corr:
            return energies, result.steps, "electronic; the seed has no free-energy correction"
        open_ = {m for m in ts_corr if result.steps[m].a in sp_corr and result.steps[m].b in sp_corr}
        g = [e + sp_corr.get(k, 0.0) / HARTREE_TO_KCAL_PER_MOL for k, e in enumerate(energies)]
        # a closed step: TS + 1 Hartree, no rate -- marked, so no one reads that as its barrier
        steps = [Step(st.a, st.b, st.ts_energy + ts_corr[m] / HARTREE_TO_KCAL_PER_MOL, st.label, st.files)
                 if m in open_ else Step(st.a, st.b, st.ts_energy + 1.0, st.label, {**st.files, "closed": True})
                 for m, st in enumerate(result.steps)]
        closed = len(result.steps) - len(open_steps)
        gap_closed = len(open_steps) - len(open_)
        view_rec.update(reach=reach, open_steps=set(open_steps), open=open_, sp_corr=sp_corr, ts_corr=ts_corr)
        for gap in free_gaps:
            gap["closed_steps"] = 1 if gap["kind"] == "ts" else sum(
                1 for m in open_steps if gap["index"] in (result.steps[m].a, result.steps[m].b))
        return g, steps, (f"free energy ({kin['temperature']:g} K, {kin.get('standard_state', '1M')})"
                          + (f"; {closed} step(s) out of reach closed" if closed else "")
                          + (f"; {len(free_gaps)} structure(s) without a correction, {gap_closed} step(s) they are "
                             "in closed" if free_gaps else ""))

    # procedure="staged": the access cutoff on the explorer's free energies
    gate: dict = {}       # the latest gate (_staged_view): "reach", the species within reach of the cutoff
    # id(step) -> (step, its files as read, TS structure, ends, thermal-correction cache key, the two end nodes
    # kept alive, {"steer": its steering key})
    ts_memo: dict = {}
    sp_memo: dict = {}    # species index -> (node, thermal-correction cache key)

    def _ts_terms(st) -> tuple:
        """(structure, ends, thermal-correction cache key) of step `st`'s TS -- (None, None, None) without a TS
        file -- read once per version of the step (the gate is asked after almost every job)."""
        files = st.files or {}
        sig = (files.get("ts"), files.get("irc"), st.a, st.b, id(result.species[st.a].node),
               id(result.species[st.b].node))
        hit = ts_memo.get(id(st))
        if hit is None or hit[0] is not st or hit[1] != sig:
            ts = _ts_structure(st)
            ends = _ts_ends(st) if ts is not None else None
            hit = ts_memo[id(st)] = (st, sig, ts, ends, free._key(ts, True, ends) if ts is not None else None,
                                     result.species[st.a].node, result.species[st.b].node, {})
        return hit[2:5]

    def _steer_key_of(kind: str, i) -> Optional[str]:
        """The steering single point's cache key of species `i` or of step `i`'s TS (None without a TS file),
        made once per version of the structure."""
        if kind == "ts":
            ts, ends, _ = _ts_terms(i)
            memo = ts_memo[id(i)][7]
            if "steer" not in memo:
                memo["steer"] = _steer_key(ts, True, ends) if ts is not None else None
            return memo["steer"]
        node = result.species[i].node
        hit = sp_memo.get(("steer", i))
        if hit is None or hit[0] is not node:
            hit = sp_memo[("steer", i)] = (node, _steer_key(node.structure, False, None))
        return hit[1]

    def _species_key(k: int) -> str:
        node = result.species[k].node
        hit = sp_memo.get(k)
        if hit is None or hit[0] is not node:
            hit = sp_memo[k] = (node, free._key(node.structure, False))
        return hit[1]

    def _thermal(key):
        """The thermal correction (kcal/mol) under cache key `key`: a number; "failed" (its Hessian failed, or the
        structure has no file); None (not computed yet)."""
        if key is None:
            return "failed"
        v = free._cache.get(key)
        if v is None or isinstance(v, str):
            return v if v is None else "failed"
        return float(min(v) if isinstance(v, tuple) else v)

    def _gated(energy: float, key) -> tuple:
        """How a structure (electronic energy, Hartree; thermal-correction cache key) stands against the access
        cutoff: (within, height above the seed in kcal/mol, "free" or "electronic", the limit compared with).
        Free energy against the cutoff when its and the seed's corrections are known; else its electronic height
        against the cutoff + PROVISIONAL_MARGIN_KCAL (closed provisionally above that)."""
        seed = result.species[0].node
        h = (float(energy) - float(seed.energy)) * HARTREE_TO_KCAL_PER_MOL
        c, c0 = _thermal(key), _thermal(_species_key(0))
        if isinstance(c, float) and isinstance(c0, float):
            return h + c - c0 <= access_cutoff_kcal, h + c - c0, "free", access_cutoff_kcal
        limit = access_cutoff_kcal + PROVISIONAL_MARGIN_KCAL
        return h <= limit, h, "electronic", limit

    def _ts_gated(st) -> tuple:
        return _gated(st.ts_energy, _ts_terms(st)[2])

    def _species_gated(k: int) -> tuple:
        return _gated(float(result.species[k].node.energy), _species_key(k))

    def _window_moved() -> bool:
        """staged: whether the deciding window of the latest view is another on the populated set as it is now
        (the view read the set of the kinetics before it)."""
        if "window_in" not in view_rec:
            return False
        populated = {k for k in set(live_kin.get("hot") or ()) | {0} if k < len(result.species)}
        now = deciding_window(*view_rec["window_in"], populated, kin["temperature"])
        which = lambda w: {m: [x["species"] for x in v["of"]] for m, v in w.items()}
        return which(now) != which(view_rec["window"])

    def _staged_view():
        """_explorer_view for procedure="staged": (species energies, steps, basis) with the reach test on free
        energies (the kinetics' own: electronic + thermal correction, above the seed's). Hessians are computed
        for what the test needs, outwards from the seed: the species within reach, the TS of every step that
        touches the reach, and the far end of such a step whose TS is not closed -- each only while its
        electronic height is within the cutoff + PROVISIONAL_MARGIN_KCAL; above that it is closed provisionally
        (view_rec["closed_why"], "provisional"). A failed Hessian closes only its own steps, as in the classic
        view. `gate` keeps the reach for the decisions between two views."""
        from mepd.discovery.energy_refine import kinetic_reach
        from mepd.discovery.kinetics import Step

        H = HARTREE_TO_KCAL_PER_MOL
        limit = access_cutoff_kcal + PROVISIONAL_MARGIN_KCAL
        mirror = _mirror_of()
        _tighten([0])
        want_sp, want_ts = {0} if _thermal(_species_key(0)) is None else set(), set()
        while True:
            if want_sp or want_ts:
                _tighten(sorted(want_sp))
                sp, ts = sorted(want_sp), sorted(want_ts)
                terms = [_ts_terms(result.steps[m]) for m in ts]
                free.corrections([result.species[k].node.structure for k in sp] + [t[0] for t in terms],
                                 [False] * len(sp) + [True] * len(ts), [None] * len(sp) + [t[1] for t in terms],
                                 [None] * len(sp) + [result.steps[m].ts_energy for m in ts])
                for note in dict.fromkeys(free.notes):
                    _emit(on_event, "warning", message=f"free energies: {note}")
                free.notes.clear()
            energies = [float(s.node.energy) for s in result.species]
            sp_c = [_thermal(_species_key(k)) for k in range(len(energies))]
            ts_c = [_thermal(_ts_terms(st)[2]) for st in result.steps]
            if not isinstance(sp_c[0], float):
                free_gaps.append({"kind": "species", "index": 0, "smiles": result.species[0].smiles,
                                  "reason": "thermal correction failed", "closed_steps": len(result.steps)})
                if "seed" not in free_said:
                    free_said.add("seed")
                    _emit(on_event, "warning", message="free energies: no correction for the seed; kinetics on "
                                                       "electronic energies")
                gate.clear()
                return energies, result.steps, "electronic; the seed has no free-energy correction"
            known = [isinstance(c, float) for c in sp_c]
            # a structure without its correction lies out of reach (1 Hartree up) until it has one
            g = [e + (c / H if ok else 1.0) for e, c, ok in zip(energies, sp_c, known)]
            g_steps = [Step(st.a, st.b, st.ts_energy + (c / H if isinstance(c, float) and known[st.a] and known[st.b]
                                                        else 1.0), st.label, st.files)
                       for st, c in zip(result.steps, ts_c)]
            reach, open_steps = kinetic_reach(g_steps, g, g[0], access_cutoff_kcal, mirror)
            h_el = lambda e: (e - energies[0]) * H
            want_sp = {k for k in reach if sp_c[k] is None and h_el(energies[k]) <= limit}
            want_ts = set()
            for m, st in enumerate(result.steps):
                if st.a not in reach and st.b not in reach:
                    continue
                c = ts_c[m]
                if c is None and h_el(st.ts_energy) <= limit:
                    want_ts.add(m)
                elif not isinstance(c, float) or h_el(st.ts_energy) + c - sp_c[0] > access_cutoff_kcal:
                    continue    # closed by its own TS: its far end is not asked for
                want_sp |= {k for k in (st.a, st.b) if sp_c[k] is None and h_el(energies[k]) <= limit}
            if not want_sp and not want_ts:
                break
        open_ = set(open_steps)
        sp_corr = {k: c for k, c in enumerate(sp_c) if isinstance(c, float)}
        ts_corr = {m: c for m, c in enumerate(ts_c) if isinstance(c, float)}

        def failed(key) -> str:
            v = free._cache.get(key) if key is not None else None
            return (f"thermal correction failed ({v[:300]})" if isinstance(v, str)
                    else "no TS geometry file" if key is None else "thermal correction failed")

        # why each step the gate closes is closed, as summary.json says it (steps[*].closed)
        closed_why, gaps = {}, {}
        for m, st in enumerate(result.steps):
            if m in open_:
                continue
            far = next((k for k in (st.a, st.b) if k not in reach), None)
            c = ts_c[m]
            ts_h = h_el(st.ts_energy) + (c - sp_c[0] if isinstance(c, float) else 0.0)
            ts_basis = "free" if isinstance(c, float) else "electronic"
            if isinstance(c, float) and ts_h > access_cutoff_kcal:
                why = {"reason": "ts_above_cutoff", "energy_used": GATE_ENERGY["free"], "value_kcal": ts_h,
                       "cutoff_kcal": access_cutoff_kcal, "ts_above_seed_kcal": ts_h}
            elif c is None and ts_h > limit:
                why = {"reason": "ts_above_cutoff", "provisional": True, "energy_used": GATE_ENERGY["electronic"],
                       "value_kcal": ts_h, "cutoff_kcal": limit, "ts_above_seed_kcal": ts_h}
            elif c == "failed":
                why = {"reason": "no_thermal_correction", "of": "ts", "why": failed(_ts_terms(st)[2])}
                gaps[("ts", m)] = why["why"]
            else:     # its TS is within the cutoff (or was never asked for: nothing reaches the step): an end is not
                k = far if far is not None else st.a if not known[st.a] else st.b
                why = {"reason": "end_out_of_reach", "species": k, "ts_above_seed_kcal": ts_h,
                       "ts_energy_used": GATE_ENERGY[ts_basis]}
                if sp_c[k] is None and h_el(energies[k]) > limit:
                    why.update(provisional=True, energy_used=GATE_ENERGY["electronic"],
                               value_kcal=h_el(energies[k]), cutoff_kcal=limit)
                elif sp_c[k] == "failed":
                    why = {"reason": "no_thermal_correction", "of": f"species {k}", "why": failed(_species_key(k))}
                    gaps[("species", k)] = why["why"]
                else:
                    why.update(energy_used="free, explorer level: the largest climb out of a well on the best "
                                           "route from the seed (null: no route)", cutoff_kcal=access_cutoff_kcal)
            closed_why[m] = why
        for (kind, i), reason in gaps.items():
            st = result.steps[i] if kind == "ts" else None
            free_gaps.append({"kind": "ts", "step": st.label, "a": st.a, "b": st.b, "reason": reason, "closed_steps": 1}
                             if kind == "ts" else
                             {"kind": "species", "index": i, "smiles": result.species[i].smiles, "reason": reason,
                              "closed_steps": sum(1 for x in result.steps if i in (x.a, x.b))})
        for gap in free_gaps:
            said = f"{gap['kind']} {gap.get('step', gap.get('index'))}: {gap['reason']}"
            if said not in free_said:
                free_said.add(said)
                _emit(on_event, "warning", message=f"free energies: no correction for {said}; its step(s) closed")
        provisional = sorted(m for m, why in closed_why.items() if why.get("provisional"))
        gate.clear()
        gate.update(reach=set(reach))
        view_rec.update(staged=True, reach=set(reach), open_steps=open_, open=open_, sp_corr=sp_corr, ts_corr=ts_corr,
                        closed_why=closed_why, gate_steps=g_steps, gate_g=g, provisional=provisional)
        out = [e + sp_corr.get(k, 0.0) / H for k, e in enumerate(energies)]
        steps = [Step(st.a, st.b, st.ts_energy + ts_corr[m] / H, st.label, st.files) if m in open_
                 else Step(st.a, st.b, st.ts_energy + 1.0, st.label, {**st.files, "closed": True})
                 for m, st in enumerate(result.steps)]
        # the deciding window (`deciding_window`), on these free energies: where the steering single points go
        # (_staged_steer_view)
        populated = {k for k in set(live_kin.get("hot") or ()) | {0} if k < len(result.species)}
        window = deciding_window(
            [(m, result.steps[m].a, result.steps[m].b, steps[m].ts_energy) for m in sorted(open_)
             if result.steps[m].files.get("verified") is True and result.steps[m].files.get("ts_kind") != "path_peak"],
            out, populated, kin["temperature"])
        view_rec["window"] = window
        view_rec["window_in"] = ([(m, result.steps[m].a, result.steps[m].b, steps[m].ts_energy) for m in sorted(open_)
                                  if result.steps[m].files.get("verified") is True
                                  and result.steps[m].files.get("ts_kind") != "path_peak"], out)
        closed = len(result.steps) - len(open_)
        return out, steps, (f"free energy ({kin['temperature']:g} K, {kin.get('standard_state', '1M')}); access "
                            "cutoff on free energies"
                            + (f"; {closed} step(s) out of reach closed" if closed else "")
                            + (f", {len(provisional)} of them provisionally (no Hessian: electronic height over the "
                               f"cutoff + {PROVISIONAL_MARGIN_KCAL:g})" if provisional else "")
                            + (f"; {len(free_gaps)} structure(s) without a correction" if free_gaps else ""))

    def _staged_steer_view(g, steps, basis, queue):
        """_free_energy_view for procedure="staged": steering single points for the seed and the deciding window
        only (_staged_view's, on its free energies `g`, `steps`: each populated species' IRC-verified open
        steps near its lowest barrier, their TSs and both their ends). Every other
        structure the kinetics use keeps its free energy at the explorer's level plus a lent shift (`lent_shifts`:
        a TS the median shift of the refined TSs of the steps that share a species with it, a species that of
        the refined species it has a step to), recorded (view_rec["lent"]; summary: shift_lent). A single point
        computed for an earlier window is used. `queue`: as _steer_shifts'."""
        from mepd.discovery.kinetics import Step

        open_ = sorted(view_rec["open"])
        window = view_rec["window"]
        sp_ask = sorted({0} | {k for m in window for k in (result.steps[m].a, result.steps[m].b)})
        ts_ask = sorted(window)
        terms = [_ts_terms(result.steps[m]) for m in ts_ask]
        asked = _steer_shifts([(result.species[k].node.structure, False, None) for k in sp_ask]
                              + [(t[0], True, t[1]) for t in terms], queue)
        keys = list(view_rec.get("steer_keys") or [])
        # every single point there is, asked for now or for an earlier window
        d_sp = {k: steer_delta.get(_steer_key_of("species", k)) for k in range(len(result.species))}
        d_ts = {m: steer_delta.get(_steer_key_of("ts", result.steps[m])) for m in open_}
        d_sp.update(zip(sp_ask, asked[:len(sp_ask)]))
        d_ts.update(zip(ts_ask, asked[len(sp_ask):]))
        sp_idx = sorted(k for k in d_sp if d_sp[k] is not None or k in sp_ask)
        ts_idx = sorted(m for m in d_ts if d_ts[m] is not None or m in ts_ask)
        key_of = dict(zip([("species", k) for k in sp_ask] + [("ts", m) for m in ts_ask], keys))
        view_rec["steer_keys"] = ([key_of.get(("species", k), _steer_key_of("species", k)) for k in sp_idx]
                                  + [key_of.get(("ts", m), _steer_key_of("ts", result.steps[m])) for m in ts_idx])
        view_rec["steer"] = (sp_idx, ts_idx, [d_sp[k] for k in sp_idx] + [d_ts[m] for m in ts_idx],
                             d_sp.get(0) is not None)
        view_rec["steer_no_ts"] = []
        if d_sp.get(0) is None:
            if queue is None:
                _emit(on_event, "warning", message="the seed's steering single point failed: kinetics at the "
                                                   "explorer's level")
            return g, steps, basis     # (live: the seed's single point is still running)
        rel_sp = {k: d - d_sp[0] for k, d in d_sp.items() if d is not None}
        rel_ts = {m: d - d_sp[0] for m, d in d_ts.items() if d is not None}
        ends_of = {m: {result.steps[m].a, result.steps[m].b} for m in open_}
        lent_ts = lent_shifts(rel_ts, {m: [o for o in open_ if o != m and ends_of[o] & ends_of[m]]
                                       for m in open_ if m not in rel_ts})
        used = sorted(view_rec["reach"] | {k for m in open_ for k in ends_of[m]})
        lent_sp = lent_shifts(rel_sp, {k: [j for m in open_ if k in ends_of[m] for j in ends_of[m] - {k}]
                                       for k in used if k not in rel_sp})
        view_rec["lent"] = {"species": lent_sp, "ts": lent_ts}
        g = [e + rel_sp.get(k, lent_sp.get(k, 0.0)) for k, e in enumerate(g)]
        steps = [Step(st.a, st.b, st.ts_energy + rel_ts.get(m, lent_ts.get(m, 0.0)), st.label, st.files)
                 for m, st in enumerate(steps)]
        return g, steps, (f"{basis}; {type(steer_engine).__name__} single points on {len(rel_sp)} species and "
                          f"{len(rel_ts)} TS(s) of the deciding windows ({len(window)} step(s)); {len(lent_ts)} open "
                          f"step(s) and {len(lent_sp)} species on a lent shift")

    def _final_record(k_steps, kinetic, beyond, view, gaps, verified_only, net) -> dict:
        """Recording only: what summary.json says of each species and step beside the kinetics' own numbers
        (docs/network-expansion.md, "What a run records"), from the last recorded kinetics (_kinetics_record's
        steps `k_steps`, result `kinetic`, the energy view's decisions `view` and `gaps`, molecule network `net`):
        the terms of each energy the kinetics used, each step's free-energy barrier on the kinetics' basis (None,
        with what the run never computed, where it has none), why the final kinetics leave a step out and the
        numbers compared, the molecules that react in it, the TSs counted as one with it. Nothing is computed
        that the run did not compute: caches are read (for a closed step whose ends have their terms, its TS
        file, once)."""
        from mepd.discovery import molecules as M
        from mepd.network_aware import accessibility

        if len(k_steps) != len(result.steps):
            raise RuntimeError("the network changed after its last recorded kinetics")
        H = HARTREE_TO_KCAL_PER_MOL
        all_steps, all_g, _ = kinetic.extended
        free_on = "sp_corr" in view
        sp_corr, ts_corr = view.get("sp_corr", {}), view.get("ts_corr", {})
        sp_idx, ts_idx, d, steered = view.get("steer") or ([], [], [], False)
        keys = view.get("steer_keys") or []
        d_sp, d_ts = dict(zip(sp_idx, d)), dict(zip(ts_idx, d[len(sp_idx):]))
        key_of = {("species", k): key for k, key in zip(sp_idx, keys)}
        key_of.update({("ts", m): key for m, key in zip(ts_idx, keys[len(sp_idx):])})

        def steer_terms(kind, i, table, key=None) -> dict:
            """How structure i's energy was moved onto the steering level: its single point's shift relative to
            the seed's, or why it has none (the explorer's energy was used)."""
            if steer_engine is None:
                return {"steer": None, "steer_shift_kcal": None}
            lent = (view.get("lent") or {}).get(kind, {})
            if steered and i in lent:      # staged: outside the deciding window (or its single point failed)
                k_ = key_of.get((kind, i), key)
                failed = k_ is not None and k_ in steer_delta and steer_delta[k_] is None
                return {"steer": "failed" if failed else "lent", "steer_shift_kcal": lent[i] * H, "shift_lent": True,
                        **({"steer_error": steer_why.get(k_)} if failed else {})}
            if not steered:
                return {"steer": "seed_failed" if view.get("steer") else "not_asked", "steer_shift_kcal": None}
            key = key_of.get((kind, i), key)
            if i in table:
                v = table[i]
            elif key is not None and key in steer_delta:
                v = steer_delta[key]     # asked for by an earlier kinetics
            else:
                return {"steer": "not_asked", "steer_shift_kcal": None}
            if v is None:
                return {"steer": "failed", "steer_shift_kcal": None, "steer_error": steer_why.get(key)}
            return {"steer": "single_point", "steer_shift_kcal": (v - d_sp[0]) * H}

        from mepd.discovery.free_energy import counted_record

        species = []
        for k in range(len(result.species)):
            rec = {"energy_terms": {"thermal_correction_kcal": sp_corr.get(k), **steer_terms("species", k, d_sp)},
                   "molecules": None}
            if molecular:
                rec["molecules"] = [{"key": key, "atoms": sorted(int(i) for i in atoms)} for atoms, key in _mol_parts(k)]
            species.append(rec)
        # the structures the kinetics use whose steering single point is missing: the explorer's energy stands in
        fallbacks = []
        if view.get("steer") and not steered:
            fallbacks.append({"kind": "all", "why": "the seed's steering single point failed: the kinetics rest on "
                                                    "the explorer's energies"})
        elif steered:
            fallbacks += [{"kind": "species", "index": k, "why": steer_why.get(key_of.get(("species", k)))}
                          for k in sp_idx if d_sp[k] is None]
            fallbacks += [{"kind": "ts", "step": m, "label": result.steps[m].label,
                           "why": steer_why.get(key_of.get(("ts", m)))} for m in ts_idx if d_ts[m] is None]
            fallbacks += [{"kind": "ts", "step": m, "label": result.steps[m].label, "why": "no TS geometry file"}
                          for m in view.get("steer_no_ts", [])]
        # the routes the reach test measured (kinetic_reach, on the energies it was given)
        if view.get("staged"):    # the routes on the gate's free energies
            acc = accessibility(view["gate_steps"], view["gate_g"], view["gate_g"][0])
        else:
            acc = accessibility(result.steps, view["e_gate"], e0) if free_on and access_cutoff_kcal is not None else {}
        left = (getattr(net, "left_out", None) or {}) if net is not None else {}
        near = {x["step"] for x in net.reactions if x.get("with_neighbours")} if net is not None else set()
        # TSs the kinetics count as one: mirror-image twins both found, one reaction found in several boxes
        group = list(range(len(result.steps)))

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        same = [tuple(p) for p in (kinetic.mirrors or {}).get("found_twins", [])]
        same += [(m, why["of"]) for m, why in left.items()
                 if why.get("reason") in ("duplicate", "counted_through_subsystem_ts")]
        for m, o in same:
            lo, hi = sorted((root(int(m)), root(int(o))))
            group[hi] = lo
        steps = []
        for m, st in enumerate(result.steps):
            a, b = st.a, st.b
            box_closed = bool(k_steps[m].files.get("closed"))
            closed = None
            if box_closed:
                closed = {"reason": "unknown", "by": "box kinetics", "energy_used": None, "value_kcal": None,
                          "cutoff_kcal": None}
                far = [k for k in (a, b) if k not in view["reach"]] if free_on else []
                if view.get("staged") and m in view["closed_why"]:
                    closed.update(view["closed_why"][m])
                    if closed["reason"] == "end_out_of_reach" and "value_kcal" not in view["closed_why"][m]:
                        closed["value_kcal"] = acc[closed["species"]].span if closed["species"] in acc else None
                elif view.get("staged"):
                    if verified_only and st.files.get("verified") is False:
                        closed.update(reason="no_irc_check")
                    elif m in beyond:
                        closed.update(reason="reached_only_through_unchecked_steps")
                elif far:
                    closed.update(reason="end_out_of_reach", species=far[0], cutoff_kcal=access_cutoff_kcal,
                                  energy_used="electronic, explorer level: the largest climb out of a well on the "
                                              "best route from the seed (null: no route)",
                                  value_kcal=acc[far[0]].span if far[0] in acc else None,
                                  ts_above_seed_kcal=(st.ts_energy - e0) * H)
                elif free_on and m not in view["open_steps"]:
                    closed.update(reason="ts_above_cutoff", cutoff_kcal=access_cutoff_kcal,
                                  energy_used="electronic, explorer level: the TS above the seed",
                                  value_kcal=(st.ts_energy - e0) * H, ts_above_seed_kcal=(st.ts_energy - e0) * H)
                elif free_on and m not in view["open"]:
                    k = next((k for k in (a, b) if k not in sp_corr), None)
                    gap = next((g for g in gaps
                                if ((g["kind"] == "ts" and g.get("step") == st.label and (g.get("a"), g.get("b")) == (a, b))
                                    if m not in ts_corr else (g["kind"] == "species" and g.get("index") == k))), None)
                    closed.update(reason="no_thermal_correction", of="ts" if m not in ts_corr else f"species {k}",
                                  why=gap["reason"] if gap else None)
                elif verified_only and st.files.get("verified") is False:
                    closed.update(reason="no_irc_check")
                elif m in beyond:
                    closed.update(reason="reached_only_through_unchecked_steps")
            elif m in left:
                closed = {"by": "molecule kinetics", "energy_used": None, "value_kcal": None, "cutoff_kcal": None,
                          **left[m]}
            terms = {"thermal_correction_kcal": ts_corr.get(m), **steer_terms("ts", m, d_ts)}
            barrier, missing = None, None
            if not box_closed:
                g_ts = float(all_steps[m].ts_energy)
                barrier = [(g_ts - float(all_g[a])) * H, (g_ts - float(all_g[b])) * H]
            else:
                # closed: its barrier on the kinetics' basis only if the run computed every term of it
                missing = [f"thermal correction of species {k}" for k in (a, b) if free_on and k not in sp_corr]
                missing += [f"steering single point of species {k}" for k in (a, b) if steered and k not in d_sp]
                ts = _ts_structure(st) if not missing else None
                if not missing and ts is None:
                    missing.append("TS geometry file")
                if not missing:
                    ends = _ts_ends(st)
                    g_ts = float(st.ts_energy)
                    if free_on:
                        c = ts_corr.get(m)
                        if c is None:
                            v = free._cache.get(free._key(ts, True, ends))
                            c = None if v is None or isinstance(v, str) else float(min(v) if isinstance(v, tuple) else v)
                        terms["thermal_correction_kcal"] = c
                        if c is None:
                            missing.append("thermal correction of the TS")
                        else:
                            g_ts += c / H
                    if steered:
                        terms.update(steer_terms("ts", m, d_ts, _steer_key(ts, True, ends)))
                        if terms["steer"] == "not_asked":
                            missing.append("steering single point of the TS")
                        elif terms["steer_shift_kcal"] is not None:
                            g_ts += terms["steer_shift_kcal"] / H
                    if not missing:
                        barrier = [(g_ts - float(all_g[a])) * H, (g_ts - float(all_g[b])) * H]
                missing = missing or None
            reacting = None
            if molecular:
                s = M.split(_mol_parts(a), _mol_parts(b), _mol_bonds(a), _mol_bonds(b))
                if s[0] != "ok":
                    reacting = {"unreadable": s[0]}
                else:
                    react = set(s[3])
                    reacting = {"atoms": [int(i) for i in s[3]], "reactants": list(s[1]), "products": list(s[2]),
                                "spectators": [{"key": key, "atoms": sorted(int(i) for i in atoms)}
                                               for atoms, key in _mol_parts(a) if not atoms <= react],
                                **({"with_neighbours": True} if m in near else {})}
            rec = _rec(st)
            staged_rec = {}
            if view.get("staged"):
                # staged: whether the step is in a deciding window, and whether the kinetics use it on a lent shift
                staged_rec = {"deciding_window": (view.get("window") or {}).get(m)}
                if steer_engine is not None:
                    lent = view.get("lent") or {}
                    staged_rec["shift_lent"] = None if box_closed or not steered else m in lent.get("ts", {})
                    # ... or with an end species on one (its barrier from that end, and its reverse rate)
                    staged_rec["end_shift_lent"] = (None if box_closed or not steered
                                                    else [k for k in (a, b) if k in lent.get("species", {})])
            if terms.get("thermal_correction_kcal") is not None:
                key = _ts_terms(st)[2] if free is not None else None      # (what the correction counted: saved with it)
                terms["counted_as"] = counted_record(st.files or {}, (result.species[st.a].node.structure,
                                                                      result.species[st.b].node.structure),
                                                     free._cache.get(key) if key is not None else None)
            steps.append({**staged_rec,
                          "free_energy_barrier_kcal": barrier, "free_energy_barrier_missing": missing,
                          "closed": closed, "ts_energy_terms": terms, "reacting": reacting, "ts_group": root(m),
                          "t_found": rec.get("t_found"), "t_opened": rec.get("t_opened"), "irc": rec.get("irc"),
                          "placeholder_reason": rec.get("placeholder_reason")})
        out = {"species": species, "steps": steps, "steer_fallbacks": fallbacks}
        if view.get("staged"):
            out["staged"] = {
                "cutoff_energy": GATE_ENERGY["free"], "provisional_margin_kcal": PROVISIONAL_MARGIN_KCAL,
                "level_margin_kcal": LEVEL_MARGIN_KCAL,
                "deciding_window_steps": [result.steps[m].label for m in sorted(view.get("window") or {})],
                **({"single_points": {"species": sum(1 for r in species if r["energy_terms"]["steer"] == "single_point"),
                                      "ts": sum(1 for r in steps if r["ts_energy_terms"]["steer"] == "single_point"),
                                      "computed": sum(v is not None for v in steer_delta.values())},
                    "shift_lent": {"species": sorted((view.get("lent") or {}).get("species", {})),
                                   "steps": [result.steps[m].label
                                             for m in sorted((view.get("lent") or {}).get("ts", {}))]}}
                   if steer_engine is not None else {}),
                # closed without a Hessian, on the electronic energy alone (steps[*].closed.provisional, and
                # reactions[*].not_searched.provisional)
                "provisional_closures": {
                    "steps": [result.steps[m].label for m in view["provisional"]],
                    "products_not_searched": sum(1 for e in result.edges
                                                 if (getattr(e, "not_searched", None) or {}).get("provisional"))}}
        return out

    def _steer_by_flux(round_edges: list[ProposedEdge]) -> list[int]:
        from mepd.discovery.kinetics import select_for_expansion

        ctx = pos["ctx"]
        ctx.setdefault("done", [])
        if "pairs" not in ctx:
            ctx["pairs"] = _new_pairs(round_edges)
        pairs = ctx["pairs"]
        if _stage("connected"):
            _connect(pairs)
            _stage_done("connected")
        _search_deferred([])   # iced channel-search pieces the round's new steps now send material to
        kinetic = _kinetics_record(pairs)
        picks = select_for_expansion(kinetic, expanded, kin["threshold"])
        _emit(on_event, "kinetics", round=rnd, flux=kinetic.flux, picks=picks)
        return picks

    def _reroute_attempts(acc) -> list:
        """Two-ended searches towards the target from the most accessible
        species not yet tried -- none if a route already reaches it."""
        if t_idx is None or reroute_attempts <= 0 or (t_idx in acc and acc[t_idx].span <= access_cutoff_kcal):
            return []
        within = [k for k, st in sorted(acc.items(), key=lambda kv: kv[1].span)
                  if st.span <= access_cutoff_kcal and k != t_idx]
        attempts = [(k, t_idx) for k in within if (k, t_idx) not in connected and (t_idx, k) not in connected]
        return attempts[:reroute_attempts]

    def _reroute(acc, attempts=None) -> tuple:
        """Target not reached within the cutoff: the target-side species to
        expand, and (`attempts` None) two-ended searches towards it run now.
        A round passes the attempts it already ran inside its own connect
        (one queue, no extra phase waiting on its slowest search). Returns
        (acc after any new searches, extra frontier); records what blocked
        the route."""
        from mepd.network_aware import accessibility, rel_kcal

        info = {"reached": t_idx in acc and acc[t_idx].span <= access_cutoff_kcal}
        if t_idx in acc:
            info["route"] = acc[t_idx].as_dict()
        if info["reached"] or reroute_attempts <= 0:
            result.rounds[-1]["target_route"] = info
            return acc, []
        if attempts is None:
            attempts = _reroute_attempts(acc)
            if attempts:
                _connect(attempts)
                acc = accessibility(result.steps, [float(sp.node.energy) for sp in result.species], e0)
        energies = [float(sp.node.energy) for sp in result.species]
        rel = [rel_kcal(e, e0) for e in energies]
        # the target's side: reachable from it over steps that could lie on a route within the cutoff
        side, todo = {t_idx}, [t_idx]
        while todo:
            u = todo.pop()
            for st in result.steps:
                for a, b in ((st.a, st.b), (st.b, st.a)):
                    if a == u and b not in side and rel_kcal(st.ts_energy, e0) <= access_cutoff_kcal \
                            and rel[b] <= access_cutoff_kcal:
                        side.add(b)
                        todo.append(b)
        blocking = [{"a": st.a, "b": st.b, "ts_rel_kcal": round(rel_kcal(st.ts_energy, e0), 2)}
                    for st in result.steps
                    if ((st.a in acc and acc[st.a].span <= access_cutoff_kcal) != (st.b in acc and acc[st.b].span <= access_cutoff_kcal))]
        info.update(reached=t_idx in acc and acc[t_idx].span <= access_cutoff_kcal,
                    tried_to_target=[list(p) for p in attempts], target_side=sorted(side), blocking_steps=blocking)
        if t_idx in acc:
            info["route"] = acc[t_idx].as_dict()
        result.rounds[-1]["target_route"] = info
        _emit(on_event, "reroute", round=rnd, **{k: v for k, v in info.items() if k != "blocking_steps"})
        extra = [k for k in side if k not in expanded and rel[k] <= access_cutoff_kcal] if not info["reached"] else []
        return acc, extra

    def _verify_needed(kinetic) -> int:
        """IRC-check the unverified steps that touch a populated species."""
        if verify is None:
            return 0
        tau = float(kin["threshold"])
        hot = _populated_boxes(kinetic, tau) if molecular else \
            {k for k in range(min(len(kinetic.flux), len(result.species)))
             if kinetic.max_concentration[k] >= tau or kinetic.flux[k] >= tau}
        items = [(n, st.files.get("ts")) for n, st in enumerate(result.steps)
                 if st.files.get("verified") is False and st.files.get("ts") and (st.a in hot or st.b in hot)]
        if not items:
            return 0
        checked = list(verify(items))
        _minimize_ends([n for _, start, end in checked for n in (start, end)])
        stepped = [(result.steps[idx], start, end) for idx, start, end in checked]
        for st, start, end in stepped:
            _irc_checked(st, start, end)
        return len(items)

    def _irc_checked(st, start, end) -> None:
        """Step `st`'s IRC ends (None: its IRC failed): the step under its real ends, or dropped."""
        asked = tuple(st.files.get("pair") or ())
        piece = (st.a, st.b)
        dropped = start is None
        duplicate = False
        # recording only: the IRC's outcome (the step's rec["irc"], or its steps_removed record)
        irc = {"t": _now(), "ok": not dropped, "asked": list(asked) or None, "searched_between": list(piece)}
        same = None
        if dropped:
            missed = asked
            irc["why"] = _irc_why(st)
        else:
            a, new_a = _species_for(start)
            b, new_b = _species_for(end)
            irc.update(ends=[a, b], new_species=[k for k, new in ((a, new_a), (b, new_b)) if new])
            # A species no proposal made, found as this IRC's end: a product of the species the search was asked
            # from, with no route to it but this step (F0007: an adduct as the end of a TS between two other
            # species, 48-81 kcal/mol up, in 11 of the 16 baseline cases of a channel found but not connected)
            if asked:
                for k, new in ((a, new_a), (b, new_b)):
                    if new and k not in asked and (_species_gated(k)[0] if staged else result.species[k].rel_energy_kcal <= (
                            access_cutoff_kcal if access_cutoff_kcal is not None else float("inf"))):
                        irc_products.append((int(asked[0]), k))
                        if staged and _species_gated(k)[2] == "electronic":   # no Hessian yet: the provisional rule
                            irc.setdefault("connected_provisionally", []).append(k)
            if a < 0 or b < 0 or a == b:
                dropped = True
            else:
                st.a, st.b = a, b
                st.files["verified"] = True
                # its real ends may be those of a step with this very TS (found from another pair): one channel
                same = next((o for o in result.steps
                             if o is not st and {o.a, o.b} == {a, b} and _same_ts(o, st.ts_energy, _ts_structure(st))),
                            None)
                duplicate = same is not None
                irc_fp = Path(st.files["ts"]).with_name(f"{Path(st.files['ts']).stem}_irc.xyz") \
                    if st.files.get("ts") else None
                if irc_fp is not None and irc_fp.exists() and not st.files.get("irc"):
                    st.files["irc"] = str(irc_fp)    # the path through the TS, for the web's step view
            missed = asked if asked and set(asked) != {a, b} else ()
        # The single TS optimization found a TS of some other step (kept,
        # under its real ends) or none: the pair asked for still needs its
        # path search -- the steps between them, intermediates included. (Not a rotamer's: its pair has its TS.)
        if len(missed) == 2 and tuple(missed) not in searched and not st.files.get("rotamer_of"):
            retry.append(tuple(missed))
            irc["path_search_asked_for"] = list(missed)
        if dropped or duplicate:
            result.steps[:] = [x for x in result.steps if x is not st]
            _left(st.label, piece[0], piece[1],
                  "irc_failed" if start is None else "same_ts_after_irc" if duplicate
                  else "irc_ends_one_species" if irc["ends"][0] == irc["ends"][1] and irc["ends"][0] >= 0
                  else "irc_end_not_a_species", irc=irc, **({"of": same.label} if duplicate else {}))
        else:
            from mepd.network_aware import log_event

            _rec(st)["irc"] = irc
            log_event({"event": "irc", "label": st.label, **{k: v for k, v in irc.items() if k != "t"}})
        # A path-search piece whose TS turned out to belong to another motion (both IRC ends one
        # species, or other species) keeps its path's highest image, as when no TS is found at all.
        fb = peak_fallback.pop(st.label, None)
        if fb is not None and (dropped or {st.a, st.b} != set(piece)):
            # ... and the pair gets all its paths sampled (conformers, mechanisms): the real TS between
            # these two ends is what the kinetics need, not the bound
            sample_more.add(frozenset(piece))
            fa, fb_, peak, fp = fb
            _add_found({"pair": (fa, fb_), "ts": peak, "label": f"{Path(fp).stem}",
                        "files": {"ts": fp, "verified": True, "ts_kind": "path_peak"},
                        "placeholder_reason": {"why": "leaf_ts_irc_failed" if start is None
                                               else "leaf_ts_irc_went_elsewhere", "ts": st.label,
                                               "irc_ends": irc.get("ends"), "error": irc.get("why")}})

    def _irc_why(st) -> Optional[str]:
        """Recording only: why step `st`'s IRC failed, as its job left it beside the TS (<stem>_irc.failed)."""
        try:
            fp = Path(st.files["ts"])
            return fp.with_name(f"{fp.stem}_irc.failed").read_text().strip()[:500]
        except Exception:
            return None

    def _verify_and_search(kinetic) -> int:
        """IRC-check the steps the kinetics need; pairs a single TS didn't
        connect get a full path search (its steps checked the same way)."""
        checked = _verify_needed(kinetic)
        while retry:
            # each search's first piece runs; its deeper pieces only once the kinetics put material at an end
            todo = list(dict.fromkeys(retry))
            retry.clear()
            searched.update(todo)
            _connect(todo, search=True)
            checked += _verify_needed(_kinetics_record(todo))
        return checked

    refined: set = set()
    # split_intermediates connected/optimistic: frozenset pair -> {"a", "b", "from", "pieces", "status", "round"};
    # status "open" until its leg is sampled, then "connected" (a step between the two now) or "undecided"
    obligations: dict = {}
    split_tally: dict = {"pieces": 0, "split_collapsed": 0, "end_not_a_species": 0, "duplicate_pieces": 0}
    bounds_memo: dict = {}
    import time as _t_mod
    split_t0 = _t_mod.monotonic()

    def _cut_kcal() -> float:
        return float("inf") if access_cutoff_kcal is None else float(access_cutoff_kcal)

    def _bounds() -> dict:
        """{species: RouteState} of its best route from the seed (`accessibility`, the access verdicts' own
        measure) over every step found and every open obligation, the latter at the higher of its two ends'
        energies (no TS can lie lower: an optimistic bound, replaced once its leg's TS is confirmed)."""
        from mepd.network_aware import accessibility

        energies = [float(s.node.energy) for s in result.species]
        edges = [(st.a, st.b, float(st.ts_energy)) for st in result.steps] + [
            (o["a"], o["b"], max(energies[o["a"]], energies[o["b"]])) for o in obligations.values()
            if o["status"] == "open"]
        key = (tuple(energies), tuple(edges))
        if bounds_memo.get("key") != key:
            bounds_memo.update(key=key, acc=accessibility(edges, energies, e0))
        return bounds_memo["acc"]

    def _bound_kcal(k: int) -> Optional[float]:
        st = _bounds().get(int(k))
        return None if st is None else float(st.span)

    conn_memo: dict = {}

    gate_rung: list = [None]   # close_rungs: the rung the gate applies now (None: the cutoff)

    def _gate_kcal(cut: Optional[float] = None) -> float:
        """The gate's level: `cut` if given, else the current rung of the closure ladder, else the cutoff."""
        if cut is not None:
            return float(cut)
        return float(gate_rung[0]) if gate_rung[0] is not None else _cut_kcal()

    def _conn_acc() -> dict:
        """split_intermediates="connected": {species: RouteState} of its best route from the seed over the verified
        steps only (files["verified"] True), by the explorer's own measure (`accessibility`, as `kinetic_reach`)."""
        from mepd.network_aware import accessibility

        energies = [float(s.node.energy) for s in result.species]
        edges = tuple((st.a, st.b, float(st.ts_energy)) for st in result.steps
                      if (st.files or {}).get("verified") is True)
        key = (tuple(energies), edges)
        if conn_memo.get("key") != key:
            acc = accessibility(edges, energies, e0)
            conn_memo.update(key=key, acc=acc, sets={})
        return conn_memo["acc"]

    def _connected(cut: Optional[float] = None) -> set:
        """split_intermediates="connected": the species the seed reaches over verified steps with the largest
        climb out of a preceding well (the route's span) within the gate's level (`_gate_kcal`) -- the explorer's
        `kinetic_reach` on verified steps."""
        acc = _conn_acc()
        c = _gate_kcal(cut)
        got = conn_memo["sets"].get(c)
        if got is None:
            got = conn_memo["sets"][c] = {k for k, rs in acc.items() if rs.span <= c} | {0}
        return got

    def _via_ok(near: int, far_kcal: float, peak_kcal: float, cut: Optional[float] = None) -> bool:
        """split_intermediates="connected": the route to `near` (connected), continued over a barrier top at
        `peak_kcal` to a minimum at `far_kcal` (kcal/mol above the seed), keeps its span within the gate's level."""
        e_near = _rel_kcal(near)
        rs = _conn_acc()[int(near)].through(e_near).over(max(peak_kcal, e_near, far_kcal)).through(far_kcal)
        return rs.span <= _gate_kcal(cut)

    def _rel_kcal(k: int) -> float:
        return (float(result.species[k].node.energy) - e0) * HARTREE_TO_KCAL_PER_MOL

    def _within_bound(k: int, cut: Optional[float] = None) -> bool:
        """connected: k is connected (`_connected`, at `cut` or the gate's level); optimistic: its bound lies within
        the cutoff."""
        if split_mode == "connected":
            return int(k) in _connected(cut)
        b = _bound_kcal(k)
        return b is not None and b <= _cut_kcal()

    def _leg_ok(a: int, b: int, peak_kcal: Optional[float] = None, cut: Optional[float] = None) -> bool:
        """The gate for a leg (`peak_kcal` None: its optimistic top, the higher end) or a known step's channel
        sampling (`peak_kcal`: its own TS, kcal/mol above the seed); see `split_intermediates`. `cut`: the level
        (default the gate's own: the current rung of the closure ladder, else the cutoff)."""
        if split_mode == "connected":
            top = max(_rel_kcal(a), _rel_kcal(b)) if peak_kcal is None else peak_kcal
            return (_within_bound(a, cut) and _via_ok(a, _rel_kcal(b), top, cut)) or \
                (_within_bound(b, cut) and _via_ok(b, _rel_kcal(a), top, cut))
        return _within_bound(a) and _within_bound(b)

    def _leg_est(ob: dict, near: int) -> Optional[float]:
        """leg_filter="band": the leg's estimated top from its connected end `near` (kcal/mol above the seed)."""
        d = (ob.get("delta") or {}).get(int(near))
        return None if d is None else _rel_kcal(near) + d

    def _leg_pass(ob: dict, cut: Optional[float] = None) -> tuple:
        """(passes the connected gate at its higher end, passes it at max(estimate, higher end))."""
        a, b = ob["a"], ob["b"]
        gate = _leg_ok(a, b, cut=cut)
        if not band_filter or not gate:
            return gate, gate
        hi = max(_rel_kcal(a), _rel_kcal(b))
        for near, far in ((a, b), (b, a)):
            if not _within_bound(near, cut):
                continue
            e = _leg_est(ob, near)
            if _via_ok(near, _rel_kcal(far), hi if e is None else max(e, hi), cut):
                return gate, True
        return gate, False

    def _leg_est_kcal(ob: dict, cut: Optional[float] = None) -> Optional[float]:
        """The lowest estimate over the leg's connected ends (over both ends when none is connected)."""
        ends = [k for k in (ob["a"], ob["b"]) if _within_bound(k, cut)] or [ob["a"], ob["b"]]
        vals = [e for e in (_leg_est(ob, k) for k in ends) if e is not None]
        return min(vals) if vals else None

    scout_cache: dict = {}        # piece file -> (peak, E start frame, E end frame, atoms) in Hartree, or an error string
    scout_time = [0.0]
    leg_sel: dict = {}

    def _scout_pieces(files: list) -> None:
        """Scout raw values for the piece files not cached yet (`scout_pieces`)."""
        import time as _tm

        todo = [f for f in dict.fromkeys(files) if f and f not in scout_cache]
        if not todo:
            return
        t0 = _tm.monotonic()
        scout_cache.update(scout_pieces(todo, engine, int(seed.structure.charge), int(seed.structure.multiplicity)))
        scout_time[0] += _tm.monotonic() - t0

    def _leg_scout(ob: dict) -> Optional[float]:
        """The leg's scout (kcal/mol above the seed) from the cached pieces, or None (recorded in ob["scout_error"])."""
        vals, errs = [], []
        n_seed = len(seed.structure.symbols)
        for f in ob.get("pieces") or []:
            raw = scout_cache.get(f)
            if raw is None:
                continue
            if isinstance(raw, str):
                errs.append(raw)
                continue
            peak, e_s, e_e, n_at = raw
            if n_at == n_seed:
                vals.append((peak - e0) * HARTREE_TO_KCAL_PER_MOL)
            else:
                low = ob["a"] if _rel_kcal(ob["a"]) <= _rel_kcal(ob["b"]) else ob["b"]
                vals.append(_rel_kcal(low) + (peak - min(e_s, e_e)) * HARTREE_TO_KCAL_PER_MOL)
        ob["scout_pieces"] = len(vals)
        if vals:
            ob["scout_kcal"] = min(vals)
            ob.pop("scout_error", None)
            return ob["scout_kcal"]
        ob["scout_kcal"] = None
        ob["scout_error"] = errs[0] if errs else "no piece file"
        return None

    def _order_kcal(a: int, b: int) -> float:
        if band_filter:
            ob = obligations.get(frozenset((a, b)))
            e = _leg_est_kcal(ob) if ob is not None else None
            if e is not None:
                return e
        if split_mode == "connected":
            return max(_rel_kcal(a), _rel_kcal(b))
        far = float("inf")
        return max(_bound_kcal(a) if _bound_kcal(a) is not None else far,
                   _bound_kcal(b) if _bound_kcal(b) is not None else far)

    def _register_pieces(pieces: list, a: int, b: int) -> None:
        """split_intermediates connected/optimistic: the pieces step (a, b)'s channel sampling left at its depth limit.
        Both ends of each are minimized and become species (a new one records `found_by`; a known one's lower
        conformer becomes its reference), and each pair of distinct species is an obligation, once."""
        if not pieces:
            return
        _minimize_ends([p[k] for p in pieces for k in ("start", "end")])
        for p in pieces:
            split_tally["pieces"] += 1
            ends = []
            for node in (p["start"], p["end"]):
                k, new = _species_for(node)
                if new:
                    result.species[k].found_by = {"source": "split", "pair": [int(a), int(b)], "piece": p.get("file")}
                ends.append(k)
            u, v = ends
            if u < 0 or v < 0:
                split_tally["end_not_a_species"] += 1
                continue
            if u == v:        # it minimized into its neighbour: no piece
                split_tally["split_collapsed"] += 1
                continue
            key = frozenset((u, v))
            if key in obligations:
                obligations[key]["pieces"].append(p.get("file"))
                split_tally["duplicate_pieces"] += 1
            else:
                obligations[key] = {"a": u, "b": v, "from": [int(a), int(b)], "pieces": [p.get("file")], "round": rnd,
                                    "status": "already_sampled" if key in refined else "open"}
            if band_filter and p.get("file"):
                d = piece_band_deltas(p["file"])     # (rise above the start frame = u, above the end frame = v)
                if d is not None:
                    deltas = obligations[key].setdefault("delta", {})
                    for k, x in ((u, d[0]), (v, d[1])):
                        deltas[k] = min(x, deltas.get(k, float("inf")))

    def _obligations_record() -> dict:
        """rounds[*]["obligations"]: counts and every leg with its status, its ends' energies and (optimistic)
        bounds. A leg not searched is "open" if the gate lets it through (only when a budget ended the sampling),
        else "above_cutoff" (connected: an end's energy above the cutoff), "no_connected_end" (connected: neither
        end connected) or "above_bound" (optimistic). Always judged at the cutoff (a closure ladder's current rung
        does not enter), so ledgers stay comparable."""
        C = _cut_kcal()
        rows = []
        for ob in obligations.values():
            a, b = ob["a"], ob["b"]
            status = ob["status"]
            if status == "open" and band_filter and _leg_ok(a, b, cut=C) and not _leg_pass(ob, cut=C)[1]:
                status = "above_estimate"
            elif status == "open" and not _leg_ok(a, b, cut=C):
                if split_mode != "connected":
                    status = "above_bound"
                elif _within_bound(a, C) or _within_bound(b, C) or max(_rel_kcal(a), _rel_kcal(b)) > _cut_kcal():
                    status = "above_cutoff"      # a connected end, but the route through the leg climbs too high
                else:
                    status = "no_connected_end"
            bounds = [_bound_kcal(a), _bound_kcal(b)] if split_mode == "optimistic" else None
            rows.append({"a": a, "b": b, "from": ob["from"], "status": status, "round": ob["round"],
                         "rel_kcal": [round(_rel_kcal(a), 3), round(_rel_kcal(b), 3)],
                         **({"bound_kcal": [None if x is None else round(x, 3) for x in bounds]} if bounds else {}),
                         **({"connected_end": [a in _connected(C), b in _connected(C)]}
                            if split_mode == "connected" else {}),
                         "pieces": len(ob["pieces"]), "piece_files": ob["pieces"],
                         **({"est_kcal": None if _leg_est_kcal(ob, C) is None else round(_leg_est_kcal(ob, C), 3)}
                            if band_filter else {}),
                         **({"scout_kcal": None if ob.get("scout_kcal") is None else round(ob["scout_kcal"], 3),
                             "scout_pieces": ob.get("scout_pieces", 0),
                             **({"scout_error": ob["scout_error"]} if ob.get("scout_error") and "scout_kcal" in ob else {})}
                            if scout_order and "scout_kcal" in ob else {}),
                         **({"why": ob["why"]} if ob.get("why") else {})})
        kinds = ("connected", "undecided", "open", "above_bound", "above_cutoff", "no_connected_end",
                 "already_sampled") + (("above_estimate",) if band_filter else ())
        counts = {k: sum(1 for r in rows if r["status"] == k) for k in kinds}
        out = {"mode": split_mode, "opened": len(rows), "searched": counts["connected"] + counts["undecided"],
               **counts, **split_tally,
               "species_from_splits": [k for k, sp in enumerate(result.species)
                                       if (getattr(sp, "found_by", None) or {}).get("source") == "split"],
               "cutoff_kcal": access_cutoff_kcal, "list": rows,
               **({"leg_order": leg_order, "scout_seconds": round(scout_time[0], 2)} if scout_order else {}),
               **({"leg_batch": batch_legs} if batch_legs else {}),
               **({"leg_explore": explore_legs} if explore_legs else {})}
        if split_mode == "connected":
            out["connected_species"] = sorted(_connected(C))
            out["front"] = {k: counts[k] for k in ("connected", "undecided", "open")}
            out["front_undecided"] = [{"a": r["a"], "b": r["b"], "rel_kcal": r["rel_kcal"],
                                       "smiles": [result.species[r["a"]].smiles, result.species[r["b"]].smiles]}
                                      for r in rows if r["status"] == "undecided"]
        return out

    def _refine_todo(kinetic) -> list:
        """(pair key, a, b) of every step the kinetics need sampled now (see `_refine_steps`)."""
        if refine is None or not (result.steps or proposed_pairs or obligations):
            return []
        if split_mode != "populated":
            return _refine_todo_reachable(kinetic)
        from mepd.network_aware import accessibility

        energies = [float(sp.node.energy) for sp in result.species]
        if staged:
            reach = set(gate.get("reach", ())) | {0}
        elif access_cutoff_kcal is not None:
            acc = accessibility(result.steps, energies, e0)
            reach = {k for k, st in acc.items() if st.span <= access_cutoff_kcal} | {0}
        else:
            reach = set(range(len(result.species)))
        tau = float(kin["threshold"])
        hot = _populated_boxes(kinetic, tau) if molecular else \
            {0} | {k for k in range(min(len(kinetic.flux), len(result.species)))
                   if kinetic.max_concentration[k] >= tau or kinetic.flux[k] >= tau}
        todo = []
        for st in result.steps:
            key = frozenset((st.a, st.b))
            if key in refined or key in {k for k, _, _ in todo}:
                continue
            open_ = _ts_gated(st)[0] if staged else (
                access_cutoff_kcal is None or (st.ts_energy - e0) * HARTREE_TO_KCAL_PER_MOL <= access_cutoff_kcal)
            if st.a in reach and st.b in reach and open_ and (st.a in hot or st.b in hot or key in sample_more):
                todo.append((key, st.a, st.b))
        # a proposed product of a populated species, whatever its single TS found: that one guess can land on
        # another mechanism and leave the direct one unsearched (formic acid: the carbene's TS instead of the
        # four-centre dehydration's)
        for key in sorted(proposed_pairs - refined - {k for k, _, _ in todo}, key=sorted):
            a, b = sorted(key)
            if a in hot or b in hot:
                todo.append((key, a, b))
        return todo

    def _refine_todo_reachable(kinetic) -> list:
        """split_intermediates connected/optimistic: every step open within the cutoff that passes the leg gate
        (`_leg_ok`), populated or not, every open leg that passes it, and (as by default) every proposed pair of a
        populated species; lowest first (`_order_kcal`), populated ends first at equal height."""
        tau = float(kin["threshold"])
        hot = _populated_boxes(kinetic, tau) if molecular else \
            {0} | {k for k in range(min(len(kinetic.flux), len(result.species)))
                   if kinetic.max_concentration[k] >= tau or kinetic.flux[k] >= tau}
        todo, keys = [], set()
        for st in result.steps:
            key = frozenset((st.a, st.b))
            if key in refined or key in keys:
                continue
            ts_kcal = (st.ts_energy - e0) * HARTREE_TO_KCAL_PER_MOL
            if split_mode == "connected":
                ok = _leg_ok(st.a, st.b, ts_kcal)       # the route over its own TS keeps the span within the cutoff
            else:
                ok = (_ts_gated(st)[0] if staged else ts_kcal <= _cut_kcal()) and _leg_ok(st.a, st.b)
            if ok:
                todo.append((key, st.a, st.b))
                keys.add(key)
        legs = []
        for key, ob in obligations.items():
            if ob["status"] == "open" and key not in refined and key not in keys and _leg_pass(ob)[1]:
                (legs if (scout_order or batch_legs) else todo).append((key, ob["a"], ob["b"]))
                keys.add(key)
        for key in sorted(proposed_pairs - refined - keys, key=sorted):
            a, b = sorted(key)
            if a in hot or b in hot:
                todo.append((key, a, b))
        todo.sort(key=lambda t: (_order_kcal(t[1], t[2]), not (t[1] in hot or t[2] in hot)))
        if not (scout_order or batch_legs):
            return todo
        # the gate-passing legs: today's order, or lowest scout first (a failed scout last); at most leg_batch of them
        legs.sort(key=lambda t: (_order_kcal(t[1], t[2]), not (t[1] in hot or t[2] in hot)))
        if scout_order:
            _scout_pieces([f for key, _, _ in legs for f in obligations[key].get("pieces") or []])
            sc = {key: _leg_scout(obligations[key]) for key, _, _ in legs}
            legs.sort(key=lambda t: (sc[t[0]] is None, sc[t[0]] if sc[t[0]] is not None else 0.0))
        chosen = legs[:batch_legs] if batch_legs else legs
        picks = ["scout"] * len(chosen)
        if explore_legs:
            import random

            pass_no = len(result.rounds[-1].get("obligation_passes", [])) + 1
            rest = sorted(legs[batch_legs:], key=lambda t: (t[1], t[2]))
            drawn = random.Random(EXPLORE_SEED * 100003 + pass_no).sample(rest, min(explore_legs, len(rest)))
            chosen = chosen + drawn
            picks += ["random"] * len(drawn)
        leg_sel.update(searched=[{"a": a, "b": b, "scout_kcal": obligations[key].get("scout_kcal"),
                                  **({"pick": pk} if explore_legs else {})}
                                 for (key, a, b), pk in zip(chosen, picks)],
                       waiting=len(legs) - len(chosen), gate_passing=len(legs))
        return todo + chosen

    def _sampled(a: int, b: int) -> tuple:
        """((structures, label) step a-b's channel sampling runs on, their subsystem or None): the two species,
        or only the molecules the step takes part in (`subsystem`) -- their conformers and paths alone."""
        na, nb = result.species[a].node, result.species[b].node
        cut = subsystem(na, nb, engine)
        return ((cut.sub(na), cut.sub(nb), f"{a}_{b}") if cut else (na, nb, f"{a}_{b}")), cut

    def _whole_sampled(out, cut):
        """A subsystem's channel sampling (`refine`'s record) back among its spectators: every structure whole,
        and each TS and IRC file written whole beside its own (`<stem>_whole.xyz`, what the kinetics read)."""
        if not out or cut is None:
            return out
        import mepd
        from mepd.discovery.free_energy import optimized_on_comment, unrecorded

        def whole(rec):
            ts = rec["ts"]   # (its frame: the conformers a channel search starts from are turned every way)
            rec = {**rec, "start": cut.whole(rec["start"], ts), "end": cut.whole(rec["end"], ts),
                   "ts": cut.whole(ts, ts)}
            files = dict(rec.get("files") or {})
            fp = Path(files["ts"])
            files["ts"] = str(fp.with_name(f"{fp.stem}_whole.xyz"))
            mepd.write_xyz(files["ts"], unrecorded(rec["ts"].structure),
                           comments=[f"E={rec['ts'].energy:.10f} {optimized_on_comment(cut.atoms)}"])
            if files.get("irc") and Path(files["irc"]).exists():
                fp = Path(files["irc"])
                files["irc"] = str(fp.with_name(f"{fp.stem}_whole.xyz"))
                mepd.write_xyz(files["irc"], [cut.whole(n, ts) for n in mepd.read_frames(fp)])
            return {**rec, "files": files}

        # (its lowest end conformers are the subsystem's, not the whole states': no species reference from them)
        return {**out, "direct": [whole(r) for r in out.get("direct", [])],
                "other": [whole(r) for r in out.get("other", [])], "conformers": [],
                "deferred": [{"start": cut.whole(p["start"], p["start"]), "end": cut.whole(p["end"], p["start"]),
                              **({"file": p["file"]} if "file" in p else {})}
                             for p in out.get("deferred", [])]}

    def _prefetch_steps(kinetic) -> None:
        """Start sampling the steps these kinetics would send to `refine` (`refine.prefetch`, if it has
        one) while the round's verification runs: its tail leaves most cores idle, and `refine` then finds
        those steps done -- or samples them again if their species changed meanwhile."""
        prefetch = getattr(refine, "prefetch", None)
        todo = _refine_todo(kinetic) if prefetch is not None else []
        if todo:
            prefetch([_sampled(a, b)[0] for _, a, b in todo])

    def _refine_steps(kinetic) -> int:
        """Channel sampling (`refine`, e.g. `mepd channels`: conformers and mechanisms of both ends, a TS and
        IRC per distinct path) for every step the kinetics need -- open within the cutoff and touching a
        populated species, or between a pair whose TS failed its IRC check -- once per species pair. Its
        direct channels replace the step's single TS; multistep routes and off-target exits join the network
        with whatever new species their IRCs end in; lower end conformers become the species' references.
        Returns the number of pairs sampled."""
        if split_mode != "populated":
            return _refine_steps_reachable(kinetic)
        todo = _refine_todo(kinetic)
        if not todo:
            if getattr(refine, "prefetch", None) is not None:
                refine([])   # ends a background sampling (`_prefetch_steps`) of steps no longer needed
            return 0
        _emit(on_event, "refining", round=rnd, total=len(todo))
        sampled = [_sampled(a, b) for _, a, b in todo]
        outs = [_whole_sampled(out, cut) for out, (_, cut) in zip(refine([item for item, _ in sampled]), sampled)]
        _minimize_ends([n for out in outs if out for n in out.get("conformers", [])]
                       + [rec[k] for out in outs if out for rec in out.get("direct", []) + out.get("other", [])
                          if "pair" not in rec for k in ("start", "end")])
        retries = _retry_calls(todo, outs, sampled)
        for (key, a, b), out, rt in zip(todo, outs, retries):
            _channels_done(key, a, b, out)
            if rt is not None:
                _retry_done(key, a, b, rt)
        result.rounds[-1].setdefault("channels_sampled", []).extend([a, b] for _, a, b in todo)
        _search_deferred([d for out in outs if out for d in out.get("deferred", [])]
                         + [d for rt in retries if rt and rt["out"] for d in rt["out"].get("deferred", [])])
        return len(todo)

    def _refine_steps_reachable(kinetic) -> int:
        """split_intermediates connected/optimistic: `_refine_steps` until nothing the gate lets through is left to
        sample -- each round of sampling registers the pieces it left (`_register_pieces`), whose legs within
        the bound are sampled next. Ends early only on `time_budget_s` or a stop request (recorded)."""
        from mepd import search_control

        total, rec = 0, result.rounds[-1]
        k_rung = 0
        if ladder:
            ladder_state["refinement"] += 1
            gate_rung[0] = ladder[0]
        try:
            return _refine_loop(kinetic, search_control, total, rec, k_rung)
        finally:
            gate_rung[0] = None

    # close_rungs: channels calls (and --channels-retry calls) and their own total_seconds, summed over the run
    ladder_state: dict = {"refinement": 0, "calls": 0, "call_seconds": 0.0, "retries": 0, "retry_seconds": 0.0}

    def _ladder_close(rec, k_rung: int) -> dict:
        """close_rungs: record rung k_rung closed (rounds[*]["ladder"]) and say so."""
        from mepd.network_aware import log_event

        c = ladder[k_rung]
        nxt = ladder[k_rung + 1] if k_rung + 1 < len(ladder) else None
        open_legs = [ob for ob in obligations.values() if ob["status"] == "open"]
        entry = {"round": rnd, "refinement": ladder_state["refinement"], "rung": c,
                 "pass": len(rec.get("obligation_passes", [])), "t": _now(),
                 "calls": ladder_state["calls"], "call_seconds": round(ladder_state["call_seconds"], 1),
                 "retries": ladder_state["retries"], "retry_seconds": round(ladder_state["retry_seconds"], 1),
                 "connected": sorted(_connected(c)),
                 "species": len(result.species),
                 "verified_steps": sum(1 for st in result.steps if (st.files or {}).get("verified") is True
                                       and st.files.get("ts_kind") != "path_peak"),
                 "legs": len(obligations),
                 "front_next_rung": None if nxt is None else sum(1 for ob in open_legs if _leg_pass(ob, cut=nxt)[1]),
                 "front_cutoff": sum(1 for ob in open_legs if _leg_pass(ob, cut=_cut_kcal())[1])}
        rec.setdefault("ladder", []).append(entry)
        log_event({"event": "ladder_closed", **{k: v for k, v in entry.items() if k != "connected"},
                   "connected_n": len(entry["connected"])})
        _emit(on_event, "ladder", rung=c, pass_=entry["pass"], calls=entry["calls"],
              connected=len(entry["connected"]), front_next=entry["front_next_rung"], front_cutoff=entry["front_cutoff"])
        return entry

    def _refine_loop(kinetic, search_control, total, rec, k_rung) -> int:
        while True:
            todo = _refine_todo(kinetic)
            why = ("time budget" if time_budget_s and _t_mod.monotonic() - split_t0 > float(time_budget_s)
                   else "stop requested" if search_control.stop_requested() else None) if todo else None
            if (scout_order or batch_legs or ladder) and not band_filter:   # this pass: legs searched, in order, and those left
                rec.setdefault("obligation_passes", []).append({
                    "pass": len(rec.get("obligation_passes", [])) + 1, "t": _now(), "calls": 0 if why else len(todo),
                    "legs_searched": [] if why else list(leg_sel.get("searched", [])),
                    "gate_passing_legs": leg_sel.get("gate_passing", 0),
                    "gate_passing_waiting": leg_sel.get("gate_passing", 0) if why else leg_sel.get("waiting", 0),
                    "legs": len(obligations), "species": len(result.species), "scout_seconds": round(scout_time[0], 2),
                    **({"rung": ladder[k_rung]} if ladder else {}),
                    **({"stopped": why} if why else {"closed": True} if not todo else {})})
                leg_sel.clear()
            if band_filter:   # the front as this pass sees it: unsearched legs through the gate / also through the estimate
                passes = [_leg_pass(ob) for ob in obligations.values() if ob["status"] == "open"]
                rec.setdefault("obligation_passes", []).append({
                    "pass": len(rec.get("obligation_passes", [])) + 1, "t": _now(), "calls": 0 if why else len(todo),
                    "gate_passing_unsearched": sum(1 for g, _ in passes if g),
                    "estimate_passing_unsearched": sum(1 for _, e in passes if e),
                    "legs": len(obligations), "species": len(result.species),
                    **({"stopped": why} if why else {"closed": True} if not todo else {})})
            if not todo:
                if ladder:
                    _ladder_close(rec, k_rung)
                    at_target = close_at is not None and abs(float(close_at) - ladder[k_rung]) <= 1e-6
                    if at_target or k_rung + 1 >= len(ladder):
                        rec.setdefault("ladder_end", []).append(
                            {"refinement": ladder_state["refinement"], "closed_to_kcal": ladder[k_rung],
                             "why": f"close_at {ladder[k_rung]} closed" if at_target else "every rung closed"})
                        result.ladder = {"closed_to_kcal": ladder[k_rung], "why": rec["ladder_end"][-1]["why"]}
                        break
                    k_rung += 1
                    gate_rung[0] = ladder[k_rung]
                    continue
                break
            if why:
                rec["obligations_stopped"] = why
                _emit(on_event, "warning", message=f"split intermediates: {why}; {len(todo)} pair(s) within the "
                                                   "barrier bound left unsampled (listed in obligations)")
                if ladder:
                    closed = [e["rung"] for e in rec.get("ladder", []) if e["refinement"] == ladder_state["refinement"]]
                    rec.setdefault("ladder_end", []).append(
                        {"refinement": ladder_state["refinement"], "closed_to_kcal": max(closed) if closed else None,
                         "why": why, "open_rung": ladder[k_rung]})
                    result.ladder = {"closed_to_kcal": max(closed) if closed else None, "why": why}
                break
            _emit(on_event, "refining", round=rnd, total=len(todo))
            sampled = [_sampled(a, b) for _, a, b in todo]
            outs = [_whole_sampled(out, cut) for out, (_, cut) in zip(refine([item for item, _ in sampled]), sampled)]
            _minimize_ends([n for out in outs if out for n in out.get("conformers", [])]
                           + [r[k] for out in outs if out for r in out.get("direct", []) + out.get("other", [])
                              if "pair" not in r for k in ("start", "end")])
            retries = _retry_calls(todo, outs, sampled)
            if ladder:
                ladder_state["calls"] += len(todo)
                ladder_state["call_seconds"] += sum(float((out or {}).get("total_seconds") or 0.0) for out in outs)
                ladder_state["retries"] += sum(1 for rt in retries if rt is not None)
                ladder_state["retry_seconds"] += sum(float((rt.get("out") or {}).get("total_seconds") or 0.0)
                                                     for rt in retries if rt is not None)
            for (key, a, b), out, rt in zip(todo, outs, retries):
                n_log = len(result.channels_log)
                _channels_done(key, a, b, out)
                if rt is not None:
                    _retry_done(key, a, b, rt)
                ob = obligations.get(key)
                if ob is not None and ob["status"] == "open":
                    ob["status"] = "connected" if any(frozenset((st.a, st.b)) == key for st in result.steps) \
                        else "undecided"
                    if not out:
                        ob["why"] = "channel sampling failed"
                    if len(result.channels_log) > n_log:
                        result.channels_log[-1]["leg"] = True
            rec.setdefault("channels_sampled", []).extend([a, b] for _, a, b in todo)
            for (key, a, b), out, rt in zip(todo, outs, retries):
                if out:
                    _register_pieces(out.get("deferred", []), a, b)
                if rt is not None and rt["out"]:
                    _register_pieces(rt["out"].get("deferred", []), a, b)
            total += len(todo)
            _save(force=True)
        rec["obligations"] = _obligations_record()
        return total

    def _channels_done(key, a, b, out) -> None:
        """Step (a, b)'s channel sampling is back (`out`; None: it failed and the step keeps its single TS)."""
        refined.add(key)
        if out:
            for node in out.get("conformers", []):
                k, _ = _species_for(node)          # the lowest conformer of each end becomes the reference
            before, kept = _supersede(key, out)
            for rec in out.get("direct", []) + out.get("other", []):
                _add_found(rec)
            after = [st for st in result.steps if frozenset((st.a, st.b)) == key]
            # what sampling changed: the step's TSs before and after, so how far a first TS overestimates its
            # barrier can be measured (the cutoff decides which steps get sampled from the first TS alone)
            result.channels_log.append({
                "a": a, "b": b, "round": rnd, "direct": len(out.get("direct", [])),
                "before": [{"label": st.label, "ts_energy": st.ts_energy, "kind": st.files.get("ts_kind", "ts"),
                            "ts": st.files.get("ts")} for st in before],
                "after": [{"label": st.label, "ts_energy": st.ts_energy} for st in after],
                **({"kept_lower": [{"label": st.label, "ts_energy": st.ts_energy} for st in kept]}
                   if keep_lower_ts else {})})

    def _supersede(key, out) -> tuple:
        """The pair's steps before its channels `out` joins, and those kept: its direct channels replace the earlier
        steps of the pair (counting both would double its rate); with keep_lower_ts an earlier verified step whose TS
        lies more than KEEP_LOWER_TS_KCAL below the lowest direct channel stays (a lower saddle the sampling missed)."""
        before = [st for st in result.steps if frozenset((st.a, st.b)) == key]
        kept = []
        if out.get("direct"):
            if keep_lower_ts:
                low = min(float(r["ts"].energy) for r in out["direct"])
                kept = [st for st in before if st.files.get("verified") is True and st.files.get("ts_kind") != "path_peak"
                        and (low - float(st.ts_energy)) * HARTREE_TO_KCAL_PER_MOL > KEEP_LOWER_TS_KCAL]
            for st in before:
                if not any(st is k for k in kept):
                    _left(st.label, st.a, st.b, "superseded_by_channel_sampling")
            result.steps[:] = [st for st in result.steps if frozenset((st.a, st.b)) != key
                               or any(st is k for k in kept)]
        return before, kept

    def _within_cutoff(a: int, b: int, kcal: float) -> bool:
        """channels_retry: an energy (kcal/mol above the seed) on the pair (a, b) "within the cutoff": the connected
        gate's own test of a top at that energy (split_intermediates="connected"), else the energy itself."""
        if access_cutoff_kcal is None:
            return True
        if split_mode == "connected":
            return _leg_ok(a, b, kcal, cut=_cut_kcal())
        return kcal <= float(access_cutoff_kcal)

    def _retry_spec(a: int, b: int, out, cut) -> Optional[dict]:
        """channels_retry: the conformer pairs of the call `out` to search again, or None (see `channels_retry`)."""
        import json as _json

        folder = (out or {}).get("folder")
        if not out or not folder:
            return None
        env = float(cut.env) if cut is not None else 0.0
        for r in out.get("direct", []):
            if r.get("files", {}).get("verified") is not False and \
                    _within_cutoff(a, b, (float(r["ts"].energy) - e0) * HARTREE_TO_KCAL_PER_MOL):
                return None
        folder = Path(folder)
        try:
            table = {m["pair"]: m for m in _json.loads((folder / "pair_mechanisms.json").read_text())}
        except (OSError, ValueError):
            table = {}
        pairs, saddles = [], []
        for fp in sorted((folder / "ts").glob("ts_pair_*_check_failed.txt")):
            try:
                if "both IRC ends are the same species" not in fp.read_text():
                    continue
                stem = fp.name[:-len("_check_failed.txt")]
                e = float(np.atleast_1d(np.loadtxt(fp.with_name(stem + ".energies")))[0]) + env
            except (OSError, ValueError, IndexError):
                continue
            kcal = (e - e0) * HARTREE_TO_KCAL_PER_MOL
            if not _within_cutoff(a, b, kcal):
                continue
            label = "pair_" + "_".join(stem.split("_")[2:4])
            m = table.get(label)
            if m is None:
                continue
            entry = {"start": int(m["start_conformer"]), "end": int(m["end_conformer"]), "mechanism": m["mechanism"]}
            if entry not in pairs:
                pairs.append(entry)
            saddles.append({"pair": label, "ts_kcal": round(kcal, 3)})
        return {"folder": str(folder), "pairs": pairs, "saddles": saddles} if pairs else None

    def _retry_calls(todo, outs, sampled) -> list:
        """channels_retry="neb": one NEB retry per qualifying call (`refine.retry`); its outs aligned with `todo`."""
        import time as _tm

        if not retry_neb:
            return [None] * len(todo)
        specs = [_retry_spec(a, b, out, cut) for (_, a, b), out, (_, cut) in zip(todo, outs, sampled)]
        jobs = [(i, sampled[i][0], specs[i]) for i in range(len(todo)) if specs[i] is not None]
        res = [None] * len(todo)
        if not jobs:
            return res
        t0 = _tm.monotonic()
        backs = refine.retry([(item, spec) for _, item, spec in jobs])
        took = _tm.monotonic() - t0
        for (i, _, spec), back in zip(jobs, backs):
            err = back.get("error") if isinstance(back, dict) and set(back) == {"error"} else None
            res[i] = {"out": _whole_sampled(back, sampled[i][1]) if back and not err else None, "spec": spec,
                      "seconds": took, **({"error": err} if err else {})}
        _minimize_ends([n for r in res if r and r["out"] for n in r["out"].get("conformers", [])]
                       + [rec[k] for r in res if r and r["out"] for rec in r["out"].get("direct", []) + r["out"].get("other", [])
                          if "pair" not in rec for k in ("start", "end")])
        return res

    def _retry_done(key, a, b, retry) -> None:
        """A call's NEB retry is back: its channels join as the call's own (supersede, keep_lower_ts), and the
        call's channels_log entry records it."""
        out = retry["out"]
        info = {"pairs": retry["spec"]["pairs"], "saddles": retry["spec"]["saddles"],
                "seconds": round(retry["seconds"], 1), "found": False, "direct_ts_kcal": []}
        if out:
            # a retry only adds: the call's own channels (and any earlier step) stay (no supersede)
            for rec in out.get("direct", []) + out.get("other", []):
                _add_found(rec)
            info["direct_ts_kcal"] = [round((float(r["ts"].energy) - e0) * HARTREE_TO_KCAL_PER_MOL, 3)
                                      for r in out.get("direct", [])]
            info["found"] = any(_within_cutoff(a, b, x) for x in info["direct_ts_kcal"])
            info["after"] = [{"label": st.label, "ts_energy": st.ts_energy} for st in result.steps
                             if frozenset((st.a, st.b)) == key]
        else:
            info["error"] = retry.get("error") or "retry failed"
        entry = next((e for e in reversed(result.channels_log) if frozenset((e["a"], e["b"])) == key), None)
        if entry is not None:
            entry["retry"] = info
        result.rounds[-1].setdefault("channels_retries", []).append({"a": a, "b": b, **info})

    def _search_deferred(pieces: list) -> None:
        """Pieces the channel searches left unsplit at their depth limit ({"start", "end"}): searched by the
        connector, as pairs of their own, only where the kinetics now put material at one of their ends --
        the test the connector's own waiting pieces get (_piece_relevant)."""
        if connect is None:
            return
        # pieces earlier calls left out are asked again: a step found since may send material their way
        pieces = deferred_iced + list(pieces)
        if not pieces:
            return
        hot = [p for p in pieces if _piece_relevant((p["start"], p["end"]), final=True)]
        deferred_iced[:] = [p for p in pieces if not any(p is h for h in hot)]
        _minimize_ends([p[k] for p in hot for k in ("start", "end")])
        pairs = []
        for p in hot:
            a, _ = _species_for(p["start"])
            b, _ = _species_for(p["end"])
            if min(a, b) < 0 or a == b or (a, b) in connected or (b, a) in connected or (a, b) in pairs:
                continue
            pairs.append((a, b))
        result.rounds[-1].setdefault("deferred", []).append({"pieces": len(pieces), "hot": len(hot),
                                                             "iced": len(deferred_iced),
                                                             "searched": [list(p) for p in pairs]})
        _connect(pairs)

    def _steer_by_access(round_edges: list[ProposedEdge]) -> list[int]:
        from mepd.network_aware import accessibility, log_event

        ctx, done = pos["ctx"], pos["ctx"].setdefault("done", [])
        if "pairs" not in ctx:
            pairs = _new_pairs(round_edges, max_rel_kcal=access_cutoff_kcal)
            ctx["skipped"] = len(_new_pairs(round_edges)) - len(pairs)
            # Searches towards a target no route reaches yet go in the same queue
            # as the round's pairs, from the species reachable before this round.
            attempts = []
            if t_idx is not None:
                attempts = [p for p in _reroute_attempts(
                    accessibility(result.steps, [float(s.node.energy) for s in result.species], e0)) if p not in pairs]
            ctx["pairs"], ctx["attempts"] = pairs, attempts
        pairs, attempts, skipped = ctx["pairs"], ctx["attempts"], ctx["skipped"]
        proposed_pairs.update(map(frozenset, pairs))
        if _stage("connected"):
            _connect(pairs + attempts)
            _stage_done("connected")
        _phase("connected", round=rnd, pairs=len(pairs) + len(attempts))
        if verify is not None:
            if _stage("verified"):
                kinetic = _kinetics_record(pairs)
                if "channels" not in ctx.get("done", []):
                    _prefetch_steps(kinetic)
                ctx["irc_verified"] = _verify_and_search(kinetic)
                _stage_done("verified")
            result.rounds[-1]["irc_verified"] = ctx["irc_verified"]
            _phase("verified", round=rnd, ircs=ctx["irc_verified"])
        if _stage("channels"):
            ctx["channels"] = _refine_steps(_kinetics_record(pairs))
            _stage_done("channels")
        _phase("channels", round=rnd, steps=ctx["channels"])
        _search_deferred([])   # iced channel-search pieces the round's new steps now send material to
        acc = accessibility(result.steps, [float(s.node.energy) for s in result.species], e0)
        extra = []
        if t_idx is not None:
            acc, extra = _reroute(acc, attempts)
        kinetic = _kinetics_record(pairs + attempts)
        tau = float(kin["threshold"])
        within = [k for k, st in acc.items() if st.span <= access_cutoff_kcal and k not in expanded]
        populated = [k for k in within if k < len(kinetic.flux)
                     and (kinetic.max_concentration[k] >= tau or kinetic.flux[k] >= tau)]
        populated.sort(key=lambda k: (-kinetic.max_concentration[k], -kinetic.flux[k]))
        picks = populated[:max(0, int(max_expand_per_round))]
        picks += [k for k in extra if k not in picks][:max(0, int(reroute_attempts))]
        result.rounds[-1]["access_gate"] = {"within_reach_unexpanded": len(within), "populated": len(populated),
                                            "capped_at": int(max_expand_per_round)}
        result.rounds[-1]["access"] = {
            "cutoff_kcal": access_cutoff_kcal, "pairs_not_connected_above_cutoff": skipped,
            "within_reach": {k: st.as_dict() for k, st in acc.items() if st.span <= access_cutoff_kcal},
            "out_of_reach": {k: st.as_dict() for k, st in acc.items() if st.span > access_cutoff_kcal}}
        log_event({"event": "access_round", "round": rnd, "species": len(result.species), "steps": len(result.steps),
                   "connected": len(pairs), "not_connected_above_cutoff": skipped, "expand_next": picks})
        _emit(on_event, "access", round=rnd, picks=picks, within=len(result.rounds[-1]["access"]["within_reach"]))
        return picks

    def _stage(name) -> bool:
        """True when this round's stage `name` is still to run (a resumed round skips the ones done)."""
        if name in pos["ctx"].get("done", []):
            return False
        pos["current"] = name
        return True

    def _stage_done(name) -> None:
        pos["ctx"].setdefault("done", []).append(name)
        pos["current"] = None
        _save(force=True)

    def _resume_connect() -> None:
        """The connect call a resumed run was cut off in: the pairs it had not finished."""
        fl = pos.get("inflight")
        if not fl:
            return
        finished = {tuple(p) for p in fl["done"]}
        todo = [tuple(p) for p in fl["pairs"] if tuple(p) not in finished]
        pos["current"], pos["inflight"] = fl.get("stage"), None
        _emit(on_event, "resumed_connect", pairs=len(todo), finished=len(finished))
        _connect(todo, search=fl["search"])
        if fl.get("stage") == "connected":
            _stage_done("connected")    # the round's own connect call: nothing else of it to run

    def _phase(name, **kw):
        from mepd.network_aware import log_event

        log_event({"event": "phase", "phase": name, **kw})

    connected: set[tuple[int, int]] = set()
    thermo_wait: dict = {}    # staged: product species -> [its node, the proposed pairs waiting for its Hessian]
    deferred_iced: list = []                # channel-search pieces no material reached yet (_search_deferred)
    retry: list = []                        # pairs whose single TS turned out to belong elsewhere
    queued_subsystem: set = set()           # whole-box TS files whose subsystem TS is queued or done (async)
    paired_subsystem: set = set()           # ... those whose job has come back: saved, the others are asked again
    irc_products: list = []                 # (asked source, species first found as an IRC end): connected (async)
    searched: set[tuple[int, int]] = set()  # pairs that already had their full path search
    expanded: set[int] = set()
    frontier = [0]
    t_idx = None
    # Where the run is, saved with the state: the round, its stage, what the round decided so far
    # ("ctx"), the stages done, and a connect call in flight.
    pos: dict = {"round": 1, "stage": "propose", "ctx": {}, "inflight": None, "current": None}
    last_save = [0.0]

    def _save(force: bool = False) -> None:
        """The state to `state_file` -- at once with `force`, else at most every two minutes."""
        import time

        if state_file is None or (not force and time.monotonic() - last_save[0] < 120.0):
            return
        last_save[0] = time.monotonic()
        _write_state(state_file, {
            "fingerprint": fingerprint,
            "result": result, "pos": pos, "connected": connected, "retry": retry, "searched": searched,
            "expanded": expanded, "frontier": frontier, "t_idx": t_idx, "refined": refined,
            "sample_more": sample_more, "peak_fallback": peak_fallback, "steer_delta": steer_delta,
            "proposed_pairs": proposed_pairs, "queued_subsystem": sorted(paired_subsystem),
            **({"thermo_wait": {k: list(v[1:]) for k, v in thermo_wait.items()}} if staged else {}),
            "free_cache": dict(free._cache) if free is not None else {},
            "deferred_iced": deferred_iced, "pending": sorted(pending) if schedule == "async" else [],
            **({"obligations": obligations, "split_tally": split_tally} if split_mode != "populated" else {}),
            "queue": connect.queue_state() if hasattr(connect, "queue_state") else None})
        if schedule == "async" and checkpoint is not None:
            checkpoint(result)   # no rounds to wait for: the network so far (steps, their TS and IRC files) for viewers

    if saved is not None:
        connected |= saved["connected"]
        retry[:] = saved["retry"]
        searched |= saved["searched"]
        expanded |= saved["expanded"]
        frontier, t_idx = list(saved["frontier"]), saved["t_idx"]
        refined |= saved["refined"]
        sample_more |= saved["sample_more"]
        proposed_pairs |= saved.get("proposed_pairs", set())
        paired_subsystem |= set(saved.get("queued_subsystem", ()))     # (a state saved before it: none)
        queued_subsystem |= paired_subsystem
        peak_fallback.update(saved["peak_fallback"])
        steer_delta.update(saved["steer_delta"])
        if free is not None:
            free._cache.update(saved["free_cache"])
        deferred_iced[:] = saved.get("deferred_iced", [])
        obligations.update(saved.get("obligations", {}))
        split_tally.update(saved.get("split_tally", {}))
        if hasattr(connect, "restore"):
            connect.restore(saved.get("queue"))
        pos.update(saved["pos"])
        _emit(on_event, "resumed", round=pos["round"], stage=pos["stage"], species=len(result.species),
              steps=len(result.steps))
    known_no_rotamers: set = set()   # TS files of known verified steps: their rotamers were the earlier run's to try

    def _import_known() -> None:
        """The known runs' species, steps, sampled pairs, steering single points and Hessians, in this run's atom
        order and species indices (see `known` above)."""
        import json
        import shutil

        from mepd.discovery.energy_refine import _Saved, _same_level
        from mepd.discovery.free_energy import step_ends
        from mepd.discovery.known import atom_order, permuted_xyz, reordered

        H = HARTREE_TO_KCAL_PER_MOL
        rec = {"used": [], "skipped": list(known.get("skipped") or []),
               "reused": {"species": 0, "steps": 0, "single_points": 0, "hessians": 0}}
        result.known = rec
        out_dir = Path(known["dir"])

        def skip(kr, why):
            rec["skipped"].append({"folder": str(kr.folder), "why": why})
            _emit(on_event, "known", message=f"known run {kr.folder} not used: {why}")

        for f, kr in enumerate(known_runs):
            if view.region is not None:
                skip(kr, "QM/MM systems are not taken as known yet")
                continue
            if kr.charge_mult not in (None, (int(charge), int(mult))):
                skip(kr, f"another charge and multiplicity {kr.charge_mult}")
                continue
            old = [x.model_copy(update={"charge": charge, "multiplicity": mult}) for x in kr.species]
            seed_node = result.species[0].node
            hit = None
            for j, x in enumerate(old):
                node = StructureNode(structure=x)
                if _connectivity_matches(seed_node, node) and (order := atom_order(seed_node, node)) is not None:
                    hit = (j, order)
                    break
            if hit is None:
                skip(kr, "the seed is none of its species, so its atoms can't be mapped onto this run's")
                continue
            j0, order = hit
            n_before, idx = len(result.species), {}
            used = {"folder": str(kr.folder), "seed_is": j0, "atom_order": "same" if order == sorted(order)
                    else "mapped", "species": 0, "species_merged": 0, "steps": 0, "single_points": 0,
                    "hessians": 0}
            structures = []   # (its structure, ours, is_ts, its TS's ends, our step) for the cache keys
            for j, (x, sp) in enumerate(zip(old, kr.summary["species"])):
                node = StructureNode(structure=reordered(x, order))
                node._cached_energy = float(sp["energy"])
                loose = bool(sp.get("loosely_minimized"))
                match = 0 if j == j0 else next((k for k in range(n_before)
                                                if _connectivity_matches(node, result.species[k].node)), None)
                structures.append((x, node.structure, False, None, None))
                if match is not None:
                    _adopt_if_lower(match, node, loose)
                    idx[j] = match
                    used["species_merged"] += 1
                    continue
                result.species.append(Species(node, sp.get("smiles") or "", 0, (float(node.energy) - e0) * H,
                                              sp.get("validation"), loose, known=str(kr.folder)))
                idx[j] = len(result.species) - 1
                used["species"] += 1
                if live.enabled:   # the web adds it to its graph, from the species it was found from
                    live._progress.append_live_event({
                        "event": "species", "index": idx[j], "parent": idx.get(kr.parent(j), 0),
                        "smiles": sp.get("smiles") or "", "energy_hartree": float(node.energy),
                        "rel_energy_kcal": result.species[-1].rel_energy_kcal, "round": 0,
                        "validation": sp.get("validation"), "xyz": node.structure.to_xyz(),
                        "caption": f"from {kr.folder.name}", "known": True})
            for st in kr.summary.get("steps") or []:
                files0 = dict(st.get("files") or {})
                a, b, src = idx.get(st["a"]), idx.get(st["b"]), kr.path(files0.get("ts"))
                if a is None or b is None or a == b or src is None:
                    continue
                label = f"known{f}_{st.get('label') or src.stem}"
                files = {k: v for k, v in files0.items()
                         if k not in ("ts", "irc", "pair", "rotamer_of", "subsystem_of")}
                ts_fp = out_dir / f"{label}.xyz"
                permuted_xyz(src, ts_fp, order)
                if src.with_name(f"{src.stem}_ends.xyz").exists():
                    permuted_xyz(src.with_name(f"{src.stem}_ends.xyz"), ts_fp.with_name(f"{label}_ends.xyz"), order)
                files["ts"] = str(ts_fp)
                irc = kr.path(files0.get("irc"))
                if irc is not None:
                    permuted_xyz(irc, out_dir / f"{label}_irc.xyz", order)
                    if irc.with_suffix(".energies").exists():
                        shutil.copyfile(irc.with_suffix(".energies"), out_dir / f"{label}_irc.energies")
                    files["irc"] = str(out_dir / f"{label}_irc.xyz")
                if files0.get("pair") and all(p in idx for p in files0["pair"]):
                    files["pair"] = [idx[p] for p in files0["pair"]]
                for link in ("rotamer_of", "subsystem_of"):     # the labels of other steps of that run: as theirs
                    if files0.get(link):
                        files[link] = f"known{f}_{files0[link]}"
                files["known"] = str(kr.folder)
                ts = StructureNode(structure=_open_structure(ts_fp).model_copy(update={"charge": charge,
                                                                                      "multiplicity": mult}))
                ts._cached_energy = float(st["ts_energy"])
                _add_found({"pair": (a, b), "ts": ts, "label": label, "files": files})
                if not result.steps or result.steps[-1].label != label:
                    continue    # the same TS as a step it has already
                used["steps"] += 1
                connected.add((a, b))
                if files.get("pair"):
                    connected.add(tuple(files["pair"]))
                if files.get("verified") is not False:
                    known_no_rotamers.add(str(ts_fp))
                its = _open_structure(src).model_copy(update={"charge": charge, "multiplicity": mult})
                its_ends = step_ends({"ts": str(src), "irc": str(irc) if irc else None}, (old[st["a"]], old[st["b"]]))
                structures.append((its, ts.structure, True, its_ends, result.steps[-1]))
            refined.update(frozenset(idx[k] for k in p) for p in kr.sampled_pairs()
                           if all(k in idx for k in p) and len({idx[k] for k in p}) == 2)
            proposed_pairs.update(frozenset(idx[k] for k in p) for p in kr.proposed_pairs()
                                  if all(k in idx for k in p) and len({idx[k] for k in p}) == 2)
            expanded.update(idx[k] for k in kr.expanded() if k in idx and idx[k] != 0)   # the seed is ours to expand
            # the cache keys of its structures, from its own atom order to ours
            if steer_saved is not None and kr.steer_dir.is_dir():
                theirs = _Saved(kr.steer_dir, steer_saved.level)
                sample = next(iter(sorted((kr.steer_dir / "single_points").glob("*.json"))), None)
                level = json.loads(sample.read_text()).get("level") if sample is not None else None
                if level is not None and not _same_level(level, steer_saved.level):
                    used["single_points_skipped"] = "another steering level"
                else:
                    for x, y, is_ts, ends, step in structures:
                        # a TS: with its step's ends (spectators apart) and whole (its bound channel)
                        for their_ends, our_ends in ([(ends, _ts_ends(step)), (None, None)] if is_ts else [(None, None)]):
                            r = theirs.get("single_points", _steer_key(x, is_ts, their_ends))
                            key = _steer_key(y, is_ts, our_ends)
                            if r is not None and key not in steer_delta:
                                steer_saved.put("single_points", key, {**r, "known_from": str(kr.folder)})
                                steer_delta[key] = r["delta_kcal"] / H
                                used["single_points"] += 1
            if free is not None and kr.free_cache:
                steering = kr.summary.get("steering") or {}
                if (steering.get("kinetics_energy") != "free" or steering.get("temperature_K") != kin["temperature"]
                        or steering.get("standard_state") != kin.get("standard_state", "1M")):
                    used["hessians_skipped"] = (f"its free energies are at {steering.get('temperature_K')} K, "
                                                f"{steering.get('standard_state')} (this run's: {kin['temperature']} K, "
                                                f"{kin.get('standard_state', '1M')})")
                else:
                    for x, y, is_ts, ends, step in structures:
                        k0, k1 = free._key(x, is_ts, ends), free._key(y, is_ts, _ts_ends(step) if step else None)
                        if k0 in kr.free_cache and k1 not in free._cache:
                            free._cache[k1] = kr.free_cache[k0]
                            used["hessians"] += 1
            elif free is not None and kr.why_no_hessians:
                used["hessians_skipped"] = kr.why_no_hessians
            rec["used"].append(used)
            for k in ("species", "steps", "single_points", "hessians"):
                rec["reused"][k] += used[k]
            _emit(on_event, "known", message=(
                f"known run {kr.folder}: {used['species']} species ({used['species_merged']} already ours), "
                f"{used['steps']} steps, {used['single_points']} steering single points, {used['hessians']} "
                f"Hessians taken; atom order {used['atom_order']}"))

    if known and saved is None:
        _import_known()
    max_species += sum(1 for sp in result.species if getattr(sp, "known", None))   # not this run's to count
    if target is not None and saved is None:
        # Round 0: the two-ended search seed -> target; its intermediates and
        # verified steps start the network.
        rnd = 0
        tnode = target.copy()
        if minimize_seed:
            opt = _optimize(engine, [StructureNode(structure=tnode.structure)], maxiter, None)[0]
            if isinstance(opt, Exception):
                raise RuntimeError(f"Could not minimize the target: {type(opt).__name__}: {opt}")
            tnode = opt
        elif tnode._cached_energy is None:
            engine.compute_energies([tnode])
        t_idx = next((k for k, sp in enumerate(result.species) if _connectivity_matches(tnode, sp.node)), None)
        if t_idx is None:
            rel = (float(tnode.energy) - e0) * HARTREE_TO_KCAL_PER_MOL
            smi = lewis_smiles(symbols, view.edges(tnode), charge, mult, allow_radicals=True,
                               allow_zwitterions=True) or ""
            result.species.append(Species(tnode.copy(), smi, 0, rel))
            t_idx = len(result.species) - 1
            _emit(on_event, "species_found", index=t_idx, smiles=smi, rel_energy_kcal=rel, round=0)
        result.rounds.append({"round": 0, "sources": [0], "target": t_idx, "proposed": 0, "new_species": [t_idx],
                              "expanded_next": [], "generator_stats": []})
        if t_idx != 0 and connect is not None:
            _connect([(0, t_idx)])
            if steer == "access":
                from mepd.network_aware import accessibility

                acc = accessibility(result.steps, [float(sp.node.energy) for sp in result.species], e0)
                acc, extra = _reroute(acc)   # the route found climbs too high: look for others at once
                # the seed first; the rest of the route only once the kinetics say material gets there
                frontier = [0] + [k for k in extra if k != 0][:max(0, int(reroute_attempts))]
                result.rounds[-1]["expanded_next"] = frontier
    if schedule == "async":
        if view.region is not None:
            raise ValueError("schedule='async' doesn't run QM/MM systems yet; use rounds.")
        gen_obj = get_generator(generator)
        job_opts = dict(generator_options or {})
        if gen_obj.kind == "structures":
            width = int(job_opts.get("parallel") or job_opts.get("n_seeds") or max(1, workers // 2))
        else:
            width = 4
        width = max(1, min(int(workers), width))
        if int(job_opts.get("n_seeds") or 0) > 0:
            # It never runs more processes than trajectories per batch: reserving more workers for it
            # (`parallel` follows --workers) left the rest idle and counted busy (4 MD runs, 10/10 busy).
            width = min(width, int(job_opts["n_seeds"]))
        if gen_obj.kind == "structures" and ("parallel" in job_opts or "parallel" in gen_obj.options):
            job_opts["parallel"] = width   # its share of the workers, not all of them

        def _propose_job(src, structure, known_smiles, gen_opts, batch_state=None):
            """In a worker: the generator's proposals for species `src`, minimized (loosely, as in rounds),
            with their Hessian checks when asked for. Proposals of species known when it was queued come
            back unminimized ("known"). `gen_opts`, a structures generator's options for `src`, are made when
            it is queued: the worker's copy of the network is the one from when its pool was forked.
            A batched generator (the reactor) runs one batch here, from `batch_state` (what its earlier
            batches for `src` left); its result then carries {"state", "done"} for the next. The seed's are one
            job, all its batches pooled (isoprene + methyl acrylate: its first batch alone filled the product cap
            with 12-18 of the seed's own products, where all four found 42-57, and its next batch then waited
            behind the TS searches; the Diels-Alder adducts were proposed in 3 of 10 instead of 9 of 10).
            Its phase, as it goes, is in live/propose_<src>.json for the live view (`_propose_progress`)."""
            node = StructureNode(structure=structure)
            meta = None
            workdir = (gen_opts or {}).get("workdir") if isinstance(gen_opts, dict) else None
            phase = _propose_progress(src, runs_from=len(list(Path(workdir).glob("run_*"))) if workdir else None)
            phase("generate")
            if gen_obj.kind == "structures" and gen_obj.propose_batch is not None and src != 0:
                gen_obj.check()
                before = len((batch_state or {}).get("proposed") or ())
                structs, new_state, done = gen_obj.propose_batch(structure, max_products=max_products,
                                                                 options=gen_opts, state=batch_state)
                props = external_proposals(structs, structure, src, start=before)
                meta = {"state": new_state, "done": bool(done)}
            elif gen_obj.kind == "structures":
                gen_obj.check()
                props = external_proposals(gen_obj.propose(structure, max_products=max_products,
                                                           options=gen_opts), structure, src)
            else:
                coords = view.coords(node)
                props, _ = propose_products(
                    generator, symbols, coords, view.edges(node), options=generator_options, charge=charge,
                    multiplicity=mult, n_break=n_break, n_form=n_form, form_distance=form_distance,
                    max_products=max_products, allow_radicals=allow_radicals, allow_zwitterions=allow_zwitterions,
                    source=src)
                props = view.keep(props)
                _build_guesses(props, node, coords, SimpleNamespace(enabled=False), width, view)
            if gen_obj.kind == "structures":
                # recording only: each product as its generator meant it, before it is minimized at this level
                from mepd.discovery.nanoreactor_generator import stereo_key

                for p in props:
                    p.key = stereo_key(p.structure)
            todo = [k for k, p in enumerate(props) if p.smiles not in known_smiles]
            eng = connect.job_inputs.engine
            phase("minimize", total=len(todo))
            opts = _optimize(eng, [StructureNode(structure=props[k].structure) for k in todo], maxiter, None,
                             fmax=loose_fmax)
            out = ["known"] * len(props)
            for k, opt in zip(todo, opts):
                out[k] = (opt, None)
            minima = [k for k, opt in zip(todo, opts) if not isinstance(opt, Exception)]
            if validate_minima is not None and minima:
                from mepd.cli_common import _fork_map
                from mepd.elementarystep import validate_minimum_with_rescue

                def check(k):
                    return validate_minimum_with_rescue(
                        out[k][0], eng, frequency_cutoff=float(validate_minima.get("frequency_cutoff", -20.0)),
                        rescue_displacement=float(validate_minima.get("rescue_displacement", 0.3)),
                        label=f"proposal {props[k].label}")

                # as many at once as the minimizations: the workers this job holds (its engine's share)
                phase("hessian", done=0, total=len(minima))
                checked = _fork_map(check, minima, int(getattr(eng, "n_parallel", 1) or 1),
                                    on_result=lambda n: phase("hessian", done=n, total=len(minima)))
                for k, res in zip(minima, checked):
                    out[k] = res
            phase("done")
            return (props, out) if meta is None else (props, out, meta)

        # The seed's proposals are the queue's first job; a later species' wait until the steps found so far have
        # their IRC checks, rotamers and channel sampling (F0007, 32 workers: the reactor for the most populated
        # adduct took all 32 workers for the last 6-13 minutes of a 30-minute budget in 9 of 10 runs, while the
        # TS searches of the endo and exo conformer pairs waited)
        connect.register("propose", _propose_job, slots=width, rank=3)

        class _SpeciesNodes:
            """The species' nodes as the queue indexes them, growing as species are found."""
            def __getitem__(self, i):
                return result.species[i].node

            def __len__(self):
                return len(result.species)

        pending: set = set(map(tuple, (saved or {}).get("pending", ())))   # pairs queued, not finished
        expanding: set = set()                                             # proposals running

        def _expandable(final: bool = False) -> list:
            """Species to propose from now: populated in the live kinetics, within reach of the cutoff, and not
            expanded yet -- the most populated first. No distance from the seed caps it: the run ends when the
            kinetics ask for nothing more, or a budget runs out (`_out_of_budget`)."""
            from mepd.network_aware import accessibility

            hot = _live_hot(final)
            if staged:    # the reach of the live kinetics' gate (_staged_view)
                reach = lambda k: k < len(result.species) and (k == 0 or k in gate.get("reach", ()))
            else:
                acc = accessibility(result.steps, [float(sp.node.energy) for sp in result.species], e0)
                reach = lambda k: k < len(result.species) and (k == 0 or (k in acc and acc[k].span <= access_cutoff_kcal))
            if molecular:
                # each molecule or encounter to probe that no box expanded (or expanding) holds: the first box
                # within reach holding it, the largest first, at most max_expand_per_round at once
                picks = [] if 0 in expanded or 0 in expanding else [0]
                for item, _, boxes in sorted(live_kin.get("items", []), key=lambda x: -x[1]):
                    if len(picks) >= max(1, int(max_expand_per_round)):
                        break
                    if any(b in expanded or b in expanding or b in picks for b in boxes):
                        continue
                    pick = next((b for b in boxes if reach(b)), None)
                    if pick is not None:
                        picks.append(pick)
                        continue
                    # nothing to run it from: said once per item (the round's "not_probed"), not skipped silently
                    net = live_kin["molecules"][0]
                    what = " + ".join(net.names[i] for i in item)
                    why = "no box holds it" if not boxes else "no box holding it is within reach of the cutoff"
                    rec = result.rounds[-1].setdefault("not_probed", {})
                    if rec.get(what) != why:
                        rec[what] = why
                        _emit(on_event, "warning", message=f"{what}: to probe, but {why}")
                return picks
            load = live_kin.get("load", {})
            picks = [k for k in hot if k not in expanded and k not in expanding and reach(k)]
            return sorted(picks, key=lambda k: -load.get(k, 1.0))

        def _proposed(src, out, final: bool = True, batch: Optional[int] = None) -> None:
            """A species' proposals are back: species and edges as in a round; pairs to new products join
            the running queue at once. `final` False: one batch of a batched generator, more to come (the
            species stays being expanded)."""
            if final or out is None:
                expanding.discard(src)
                expanded.add(src)
            rec = result.rounds[-1]
            if out is None:     # not counted as expanded: said in the round (the why: the queue's job event)
                rec.setdefault("proposals_failed", []).append(src)
                _emit(on_event, "warning", message=f"proposals for species {src} failed")
                return
            if src not in rec["sources"]:
                rec["sources"].append(src)
            props, res = out
            rec["proposed"] += len(props)
            known = {sp.smiles: k for k, sp in enumerate(result.species) if sp.smiles}
            edges = []
            for p, r in zip(props, res):
                if r == "known":
                    if p.smiles in known:
                        edges.append(ProposedEdge(p.source, p, "known_species", known[p.smiles], True))
                    continue
                opt, record = r
                if isinstance(opt, Exception):
                    edge = ProposedEdge(p.source, p, "failed", error=f"{type(opt).__name__}: {opt}")
                elif record is not None and not record["is_minimum"]:
                    edge = ProposedEdge(p.source, p, "not_minimum", error=str(record.get("validation")))
                    result.rejected.append(opt.copy())
                else:
                    edge = _classify(p, StructureNode(structure=p.structure), opt, record)
                edges.append(edge)
            for edge in edges:
                edge.batch = batch
                result.edges.append(edge)
                live.finish(edge, result.species)
                if edge.outcome == "new_species":
                    rec["new_species"].append(edge.target)
            pairs = _new_pairs(edges, max_rel_kcal=access_cutoff_kcal)
            if staged:
                pairs = _await_thermo(pairs)    # a product without its Hessian yet: its pair waits for it
            proposed_pairs.update(map(frozenset, pairs))
            connected.update(pairs)
            pending.update(pairs)
            _phase("proposed", round=rnd, source=src, proposals=len(props), pairs=len(pairs))
            if pairs:
                connect.add_pairs(pairs)
            _save()
            _follow_up()

        def _thermo_job(structure):
            """In a worker (staged): a proposed product minimized tightly, with its thermal correction as the
            kinetics compute it: (minimum, cache key, the correction or why it failed)."""
            opt = _optimize(connect.job_inputs.engine, [StructureNode(structure=structure)], maxiter, None)[0]
            if isinstance(opt, Exception):
                raise opt
            if not _connectivity_matches(opt, StructureNode(structure=structure)):
                return opt, None, None      # another species' minimum: no Hessian of this one to take
            try:
                corr = free._correction(opt.structure, False)
            except Exception as exc:
                corr = f"{type(exc).__name__}: {exc}"
            return opt, free._key(opt.structure, False), corr

        def _await_thermo(pairs: list) -> list:
            """staged: of the pairs the provisional rule lets through, those to search now. A pair whose product
            has no thermal correction yet waits for one (a job of the queue, at its pair's rank): its free energy
            decides whether the pair is searched and sampled (`_thermo_back`)."""
            go = []
            for pair in pairs:
                k = pair[1]
                if _thermal(_species_key(k)) is not None:
                    go.append(pair)
                    continue
                connected.add(pair)     # (not proposed again, and the run not settled, while it waits)
                pending.add(pair)
                thermo_wait.setdefault(k, [result.species[k].node]).append(pair)
                if len(thermo_wait[k]) == 2:
                    # (a seed pair's product: its Hessian at the rank of the seed's own reactions)
                    connect.submit("thermo_seed" if 0 in pair else "thermo", (result.species[k].node.structure,),
                                   lambda out, k=k: _thermo_back(k, out), label=f"species {k}")
            return go

        def _resume_thermo() -> None:
            """A resumed staged run: the pairs that waited for their product's Hessian wait for it again."""
            waiting = [tuple(p) for ps in (saved or {}).get("thermo_wait", {}).values() for p in ps]
            connected.difference_update(waiting)
            go = _await_thermo(waiting)
            proposed_pairs.update(map(frozenset, go))
            connected.update(go)
            pending.update(go)
            if go:
                connect.add_pairs(go)

        def _thermo_back(k, out) -> None:
            """A product's Hessian is back (None: its minimization failed, and its pairs are searched): the
            species takes the tight minimum, and each waiting pair is searched if the product's free energy is
            within the cutoff, else recorded as not searched."""
            sp = result.species[k]
            node, *waiting = thermo_wait.pop(k)
            if out is not None and sp.node is node:     # (not if a lower conformer was adopted meanwhile)
                opt, key, corr = out
                if key is not None and _connectivity_matches(opt, sp.node):
                    sp.loose = False
                    sp.node = opt.copy()
                    sp.rel_energy_kcal = (float(opt.energy) - e0) * HARTREE_TO_KCAL_PER_MOL
                    free._cache.setdefault(key, corr)
                else:   # it stays loosely minimized, without a Hessian: judged by the provisional rule
                    _emit(on_event, "warning", message=f"species {k}: its tight minimization changed its "
                                                       "connectivity; no Hessian taken, its pairs are judged on "
                                                       "its electronic energy")
            if _thermal(_species_key(0)) is None:       # (no kinetics yet: the seed's own, which it is measured from)
                _tighten([0])
                free.corrections([result.species[0].node.structure], [False])
            within, value, basis, limit = _species_gated(k)
            for pair in waiting:
                if within:
                    proposed_pairs.add(frozenset(pair))
                    connect.add_pairs([pair])
                    continue
                connected.discard(pair)
                pending.discard(pair)
                for e in result.edges:
                    if (e.source, e.target) == pair and getattr(e, "not_searched", None) is None:
                        e.not_searched = {"reason": "product_above_cutoff", "energy_used": GATE_ENERGY[basis],
                                          "value_kcal": value, "cutoff_kcal": limit,
                                          **({"provisional": True} if basis == "electronic" else {})}
            _save()
            _follow_up()

        def _submit_propose(k, gen_opts, batch_state=None) -> None:
            known_smiles = frozenset(sp.smiles for sp in result.species if sp.smiles)
            batch = int((batch_state or {}).get("batch") or 0)
            label = f"species {k}" + (f" · batch {batch + 1}" if gen_obj.propose_batch is not None and k != 0 else "")
            connect.submit("propose", (k, result.species[k].node.structure, known_smiles, gen_opts, batch_state),
                           lambda out, k=k: _propose_back(k, out, gen_opts), label=label)

        def _propose_back(k, out, gen_opts) -> None:
            """A propose job is back. A batched generator's batch: its products join the network at once
            (minimized, their pairs queued, the live view told) and the species' next batch is queued at
            once, while those are connected -- until it converged, ran its last batch, or a budget ran out."""
            if out is None or len(out) == 2:
                _proposed(k, out)
                return
            props, res, meta = out
            more = not meta["done"] and not _out_of_budget()
            _proposed(k, (props, res), final=not more,
                      batch=meta["state"].get("batch") if isinstance(meta.get("state"), dict) else None)
            if more:
                _submit_propose(k, gen_opts, meta["state"])

        def _expand_now(final: bool = False) -> bool:
            picks = _expandable(final)
            for k in picks:
                expanding.add(k)
                # (staged: its products have no thermal correction: the provisional rule on electronic heights)
                _submit_propose(k, _generator_cutoff(generator, dict(job_opts),
                                                     access_cutoff_kcal + (PROVISIONAL_MARGIN_KCAL if staged else 0.0),
                                                     result.species[k]))
            if picks:
                _emit(on_event, "expanding", round=rnd, species=picks)
            return bool(picks)

        # Everything the rounds do between their connect calls -- IRC checks, channel sampling, steering
        # single points -- runs here as jobs of the same queue, each queued the moment the live kinetics ask
        # for it (`_follow_up`, after every result): no stage waits for another to finish. Channel sampling
        # is its conformer pairs, each connected by the queue like any pair (a fast TS, a path search only
        # if that fails).
        def _minimized(nodes) -> list:
            return _optimize(connect.job_inputs.engine, [StructureNode(structure=n.structure) for n in nodes],
                             maxiter, None)

        def _irc_job(ts_file):
            """In a worker: a step's IRC, its two ends minimized."""
            _, start, end = verify([(0, ts_file)])[0]
            return None if start is None else (start, end, _minimized([start, end]))

        def _channels_job(a, b, label, cut=None):
            """In a worker: a step's conformers and atom-mapped conformer pairs (`refine.pairs`). A subsystem's
            (`_sampled`) pairs are put back among its spectators; its conformers are the subsystem's, not the
            whole states', so they give its species no reference."""
            out = refine.pairs((a, b, label))
            if not out or cut is None:
                return out
            missing = [n for pair in out["pairs"] for n in pair if n._cached_energy is None]
            if missing:   # (each pair's TS search measures its env from them: `subsystem`)
                connect.job_inputs.engine.compute_energies(missing)
            return {**out, "start": [], "end": [], "pairs": [(cut.whole(x, x), cut.whole(y, x)) for x, y in out["pairs"]]}

        def _rotamer_job(guess, fp, core, ends, parent, say=False):
            """In a worker: a TS optimized from one rotamer guess of a step's TS (`ts_rotamer_guesses`), written
            to `fp` with its parent's IRC ends beside it (`<stem>_ends.xyz`, what tells its spectators); None
            unless every distance of the reacting `core` stayed within CORE_TOLERANCE_ANG of the guess's (the
            parent's): it went to another TS. With free energies, also its (cache key, thermal correction), as the
            queue's own TS jobs compute it. A TS with spectators is optimized on its subsystem (`subsystem`, put
            back among them as its `parent` TS has them). `say` (the pairing job, _queue_subsystem_ts): where it
            keeps nothing it returns why (horizontal.NotKept) -- the TS optimization failed, the reacting core
            moved (which distance, by how much) -- for the job log and the run's record."""
            import mepd
            from mepd.cli_conformers import CORE_TOLERANCE_ANG
            from mepd.discovery.horizontal import NotKept

            eng = connect.job_inputs.engine
            cut = subsystem(*(StructureNode(structure=e) for e in ends), eng, ref=StructureNode(structure=parent))
            node = StructureNode(structure=guess)
            try:
                ts = mepd.find_ts(cut.sub(node) if cut else node, eng,
                                  maxiter=int(getattr(connect, "fast_ts_steps", 300)), continue_unconverged=0)
            except Exception as exc:
                if not say:
                    raise
                return NotKept(f"TS optimization on the subsystem failed: {type(exc).__name__}: {str(exc)[:200]}")
            ts = cut.whole(ts) if cut else ts
            x0, x1 = (np.asarray(s.geometry, dtype=float) / ANGSTROM_TO_BOHR for s in (guess, ts.structure))
            moved = max(((abs(np.linalg.norm(x1[i] - x1[j]) - np.linalg.norm(x0[i] - x0[j])), i, j) for i, j in core),
                        default=(0.0, 0, 0))
            if moved[0] > CORE_TOLERANCE_ANG:
                sy = [str(s) for s in guess.symbols]
                return NotKept(f"the reacting core moved: {sy[moved[1]]}{moved[1]}-{sy[moved[2]]}{moved[2]} by "
                               f"{moved[0]:.2f} A (limit {CORE_TOLERANCE_ANG:g}): another TS") if say else None
            fp = Path(fp)
            from mepd.discovery.free_energy import optimized_on_comment, unrecorded

            mepd.write_xyz(fp, unrecorded(ts.structure),
                           comments=[f"E={ts.energy:.10f} {optimized_on_comment(cut.atoms if cut else None)}"])
            mepd.write_xyz(fp.with_name(f"{fp.stem}_ends.xyz"), [StructureNode(structure=e) for e in ends])
            corr = None
            if free is not None:
                try:
                    st = _open_structure(fp).model_copy(update={"charge": guess.charge,
                                                                "multiplicity": guess.multiplicity})
                    corr = (free._key(st, True, ends), free._correction(st, True, ends, float(ts.energy)))
                except Exception:
                    corr = None    # the kinetics compute it, or keep the electronic energy (said)
            return ts, str(fp), corr

        def _steer_job(item):
            try:
                return _single_point(item, engine, steer_engine)
            except Exception as exc:
                return f"{type(exc).__name__}: {exc}"

        if staged:
            from mepd.discovery.horizontal import SEED_RANK as _seed_rank

            connect.register("thermo", _thermo_job, rank=2)     # (as a TS search; a seed pair's: at the seed's rank)
            connect.register("thermo_seed", _thermo_job, rank=_seed_rank)
        if verify is not None:
            connect.register("irc", _irc_job, rank=1)
        if refine is not None:
            if not hasattr(refine, "pairs"):
                raise ValueError("schedule='async' needs a `refine` with `pairs` (its conformer pairs).")
            connect.register("channels", _channels_job, slots=int(getattr(refine, "width", 1)))
            if verify is not None:
                connect.register("rotamer", _rotamer_job, rank=1)
        if steer_engine is not None and not getattr(steer_engine, "holds_torch_model", False):
            from mepd.discovery.energy_refine import _single_point

            from mepd.discovery.horizontal import SEED_RANK

            # (staged: the deciding window's single points start before anything else, the seed's own jobs too)
            connect.register("steer", _steer_job, slots=int(getattr(steer_engine, "threads", 1) or 1),
                             rank=SEED_RANK - 2 if staged else 0)
            live_steer[0] = lambda key, item: _queue_steer(key, item)
        queued_irc: set = set()       # TS files whose IRC is queued or done
        queued_channels: set = set()  # species pairs whose sampling is queued or done
        queued_steer: set = set()     # steering single points queued
        queued_rotamers: set = set(known_no_rotamers)  # TS files whose rotamers are queued or done
        queued_subsystem.update(known_no_rotamers)

        lowest_ts: dict = {"steps": -1, "pairs": {}}   # species pair -> its lowest TS energy, at that many steps

        def _height(key) -> float:
            """kcal/mol above the seed of the lowest TS found between a species pair so far -- or, with none yet
            (its single TS failed or belongs to another step), of the higher of the two species, which no TS
            between them can lie below -- as the queue asks it each time it orders its waiting jobs: the channels
            of the lowest steps are sampled first. F0007's endo and exo steps, the two the selectivity rests on,
            waited 4-12 minutes behind the conformer pairs of 35-42 steps that carry no flux, all queued with the
            seed's proposals before any of their TSs was found; an exo adduct whose single TS's IRC went
            elsewhere waited 12 minutes more when a pair without a TS came last."""
            if staged:    # on the gate's heights: free energies where the thermal corrections are known
                stamp = (len(result.steps), len(free._cache))
                if lowest_ts["steps"] != stamp:
                    pairs = {}
                    for st in result.steps:
                        k, h = frozenset((st.a, st.b)), _ts_gated(st)[1]
                        pairs[k] = min(pairs.get(k, h), h)
                    lowest_ts.update(steps=stamp, pairs=pairs)
                h = lowest_ts["pairs"].get(key)
                return h if h is not None else max(_species_gated(k)[1] for k in key)
            if lowest_ts["steps"] != len(result.steps):
                pairs: dict = {}
                for st in result.steps:
                    k = frozenset((st.a, st.b))
                    pairs[k] = min(pairs.get(k, st.ts_energy), st.ts_energy)
                lowest_ts.update(steps=len(result.steps), pairs=pairs)
            e = lowest_ts["pairs"].get(key)
            if e is None:
                e = max(float(result.species[k].node.energy) for k in key)
            return (e - e0) * HARTREE_TO_KCAL_PER_MOL

        def _queue_rotamers(st) -> int:
            """The rotamers of step `st`'s TS (`ts_rotamer_guesses`, about its rotatable bonds), each a TS search
            of the queue's. F0007: the single TS of each adduct is the conformer its proposal happened to be in
            (endo s-trans, exo with the ester E: 1.5 and 7 kcal/mol over the lowest); turning the acrylate and
            ester bonds of those two TSs gives the endo s-cis, exo s-cis and exo s-trans ones."""
            ts = _ts_structure(st)
            if ts is None:
                return 0
            ends = _ts_ends(st)
            guesses, core = ts_rotamer_guesses(ts, ends)
            from mepd.discovery.free_energy import FreeEnergies

            # a spectator's rotamers are no TS's: it is not in the TS's search (subsystem), and counts apart
            # (which atoms react: from its ends, whatever it was optimized on)
            react = (FreeEnergies(None, 298.15, by_record=False)._groups(ts, True, ends)
                     or [list(range(len(ts.symbols)))])[0]
            guesses = [(g, what) for g, what in guesses
                       if not np.allclose(np.asarray(g.geometry)[react], np.asarray(ts.geometry)[react])]
            stem = Path(st.files["ts"]).stem
            for k, (guess, what) in enumerate(guesses):
                connect.submit("rotamer", (guess, str(Path(st.files["ts"]).with_name(f"{stem}_rot{k}.xyz")), core,
                                           ends, ts),
                               lambda out, a=st.a, b=st.b: _rotamer_back(a, b, stem, out),
                               label=f"{st.a}→{st.b} · {stem} turned {what}",
                               priority=_ts_gated(st)[1] if staged else (st.ts_energy - e0) * HARTREE_TO_KCAL_PER_MOL)
            return len(guesses)

        def _queue_subsystem_ts(st) -> int:
            """A TS optimized on the whole box whose two IRC ends leave a molecule as it was (the same atoms
            with the same bonds at both ends: `subsystem`'s reading, so a molecule that hands an atom on is
            not one) also gets a TS on the other atoms: the queue's rotamer job with the TS itself as the
            guess, which optimizes it on that subsystem, keeps it only if the reacting core stayed, and
            writes it as `<stem>_sub`, one more TS of the step, IRC-checked like any. Both stay: the
            whole-box TS counts as one molecule, this one with the unchanged molecules apart."""
            from mepd.discovery.free_energy import FreeEnergies, optimized_on

            ts = _ts_structure(st)
            if ts is None or optimized_on(ts) != list(range(len(ts.symbols))):
                return 0
            ends = _ts_ends(st)
            if len(FreeEnergies(None, 298.15).parts(ends[0].model_copy(update={"extras": {}}), True, ends)) == 1:
                return 0
            stem = Path(st.files["ts"]).stem
            core = sorted(graph_edges(StructureNode(structure=ends[0])) ^ graph_edges(StructureNode(structure=ends[1])))
            sub = Path(st.files["ts"]).with_name(f"{stem}_sub.xyz")
            if not any((o.files or {}).get("ts") == str(sub) for o in result.steps):
                # a `_sub` a stopped run left without its step is written again: the IRC check an earlier life
                # left beside it is not this TS's. (One a step owns is not touched: the job's TS is then
                # dropped as the same TS, and the step keeps its files.)
                for old in ("_irc.xyz", "_irc.energies", "_irc.failed"):
                    sub.with_name(f"{sub.stem}{old}").unlink(missing_ok=True)

            def back(out, a=st.a, b=st.b, fp=st.files["ts"], parent=st.label):
                paired_subsystem.add(fp)     # done only now: a job the run stopped under is asked again on resume
                if out is None or isinstance(out, str):      # kept nothing: said in the record, with the job's reason
                    _left(f"{stem}_sub", a, b, "subsystem_ts_not_kept", of=parent,
                          why=str(out) if out is not None else "its job failed (the job log says how)")
                    out = None
                _rotamer_back(a, b, stem, out, subsystem_of=parent)

            connect.submit("rotamer", (ts, str(sub), core, ends, ts, True), back,
                           label=f"{st.a}→{st.b} · {stem} on its reacting molecules",
                           priority=_ts_gated(st)[1] if staged else (st.ts_energy - e0) * HARTREE_TO_KCAL_PER_MOL)
            return 1

        def _rotamer_back(a, b, parent, out, subsystem_of=None) -> None:
            """A rotamer of TS `parent` is back: one more TS between its ends (unless the same TS is there
            already), IRC-checked like any; an IRC that fails drops it, and asks for no path search.
            `subsystem_of`: the label of the whole-box step it is the subsystem TS of (_queue_subsystem_ts),
            kept in its files: the link the molecule kinetics count the two as one TS by."""
            if out is not None:
                ts, fp, corr = out
                if corr is not None and free is not None:
                    free._cache[corr[0]] = corr[1]
                _add_found({"pair": (a, b), "ts": ts, "label": Path(fp).stem,
                            "files": {"ts": fp, "verified": False, "rotamer_of": parent, "pair": [a, b],
                                      **({"subsystem_of": subsystem_of} if subsystem_of else {})}})
            _save()
            _follow_up()

        def _queue_steer(key, item) -> None:
            if key in queued_steer:
                return
            queued_steer.add(key)

            def back(r):
                if r is None or isinstance(r, str):
                    _emit(on_event, "warning", message=f"steering single point failed ({r}): explorer energy used")
                    steer_delta[key] = None
                    steer_why[key] = str(r)
                else:
                    steer_saved.put("single_points", key, r)
                    steer_delta[key] = r["delta_kcal"] / HARTREE_TO_KCAL_PER_MOL
                live_kin["version"] += 1
                _follow_up()

            connect.submit("steer", (item,), back, label=f"{item.kind} {key[:8]}")

        def _irc_back(st, out) -> None:
            if any(x is st for x in result.steps):     # (channel sampling may have replaced it meanwhile)
                start = end = None
                if out is not None:
                    start, end, opts = out
                    premin[id(start)], premin[id(end)] = (start, opts[0]), (end, opts[1])
                _irc_checked(st, start, end)
                result.rounds[-1]["irc_verified"] = result.rounds[-1].get("irc_verified", 0) + 1
                if staged:
                    live_kin["version"] += 1    # a verified step may join a deciding window: the kinetics look again
            _save()
            _follow_up()

        def _channels_back(key, a, b, out, priority=0.0) -> None:
            """A step's conformer pairs are back: the lowest conformer of each end becomes its species'
            reference if lower, and every pair joins the queue (`ch_<a>_<b>_<k>`) at the step's `priority`."""
            refined.add(key)
            rec = result.rounds[-1]
            rec.setdefault("channels_sampled", []).append([a, b])
            rec["channels"] = len(rec["channels_sampled"])
            if out:
                for pool in (out["start"], out["end"]):
                    with_e = [n for n in pool if getattr(n, "_cached_energy", None) is not None]
                    if with_e:
                        low = min(with_e, key=lambda n: float(n.energy))
                        premin[id(low)] = (low, low)       # minimized by the job
                        _species_for(low)
                for k, (x, y) in enumerate(out["pairs"]):
                    connect.add_channel((a, b), x, y, f"ch_{a}_{b}_{k}", priority=priority)
                rec["channel_pairs"] = rec.get("channel_pairs", 0) + len(out["pairs"])
            _save()
            _follow_up()

        def _follow_up(final: bool = False) -> bool:
            """Queue whatever the live kinetics now ask for; True if anything was queued. Nothing once a budget
            ran out: the queue then cancels the jobs running and ends."""
            if _out_of_budget():
                return False
            steers = len(queued_steer)
            hot = _live_hot(final)          # (queues the steering single points they lack: queued work too)
            n = len(queued_steer) - steers
            if verify is not None:          # IRC checks of the steps that touch a populated species
                for st in list(result.steps):
                    fp = st.files.get("ts")
                    if st.files.get("verified") is False and fp and fp not in queued_irc and (st.a in hot or st.b in hot):
                        queued_irc.add(fp)
                        connect.submit("irc", (fp,), lambda out, st=st: _irc_back(st, out),
                                       label=f"{st.a}→{st.b} · {Path(fp).stem}")
                        n += 1
            todo = [p for p in dict.fromkeys(retry) if p not in searched]   # pairs an IRC check sent back
            retry.clear()
            ends = [p for p in dict.fromkeys(irc_products) if p not in connected and p[::-1] not in connected]
            irc_products.clear()
            if ends:                                # each new IRC-end species from the species it was asked from
                connected.update(ends)
                pending.update(ends)
                connect.add_pairs(ends)
                n += len(ends)
            if todo:
                searched.update(todo)
                connected.update(todo)
                pending.update(todo)
                connect.add_pairs(todo, search=True)
                n += len(todo)
            if refine is not None and live_kin.get("k") is not None:       # channel sampling, lowest steps first
                for key, a, b in _refine_todo(live_kin["k"]):
                    if key not in queued_channels:
                        queued_channels.add(key)
                        h = lambda key=key: _height(key)
                        item, cut = _sampled(a, b)
                        connect.submit("channels", item + (() if cut is None else (cut,)),
                                       lambda out, key=key, a=a, b=b, h=h: _channels_back(key, a, b, out, h),
                                       label=f"{a}→{b}", priority=h)
                        n += 1
            if refine is not None and verify is not None and free is not None:
                # every IRC-checked whole-box TS with a molecule that takes no part: also on its subsystem.
                # Whatever its height: counted whole it lies a molecule's entropy higher than that TS will
                for st in list(result.steps):
                    fp = st.files.get("ts")
                    if (fp and st.files.get("verified") is True and st.files.get("irc") and fp not in queued_subsystem
                            and "rotamer_of" not in st.files and st.files.get("ts_kind") != "path_peak"):
                        queued_subsystem.add(fp)
                        n += _queue_subsystem_ts(st)
            if refine is not None and verify is not None:
                # the rotamers of every IRC-checked TS the kinetics use
                for st in list(result.steps):
                    fp = st.files.get("ts")
                    if (fp and st.files.get("verified") is True and st.files.get("irc") and fp not in queued_rotamers
                            and "rotamer_of" not in st.files and st.files.get("ts_kind") != "path_peak"
                            and (st.a in hot or st.b in hot)
                            and (_ts_gated(st)[0] if staged
                                 else (st.ts_energy - e0) * HARTREE_TO_KCAL_PER_MOL <= access_cutoff_kcal)):
                        queued_rotamers.add(fp)
                        n += _queue_rotamers(st)
            return _expand_now(final) or n > 0

        def _found_async(found) -> None:
            _add_found(found)
            _save()
            _follow_up()

        def _pair_done_async(pair) -> None:
            pending.discard(tuple(pair))
            _save()

        import time as _time

        from mepd import search_control

        deadline = _time.monotonic() + float(time_budget_s) if time_budget_s else None
        stopped = [None]

        def _settled() -> bool:
            """The predicted product distribution settled (SETTLE_KCAL): the seed's proposals are back and each
            pair they gave is searched, no steering single point is out, and every live kinetics of the last
            SETTLE_S seconds and the last SETTLE_UPDATES is within `settle_kcal` of the latest."""
            import bisect

            if (not settle_kcal or 0 not in expanded or any(0 in p for p in pending)
                    or any(key not in steer_delta for key in queued_steer)):
                return False
            i = bisect.bisect_right([t for t, _ in settle_hist], _time.monotonic() - SETTLE_S) - 1
            lo = min(i, len(settle_hist) - 1 - SETTLE_UPDATES)
            if lo < 0:
                return False
            last = settle_hist[-1][1]
            return all(_ratios_moved(h, last, float(kin["temperature"])) <= settle_kcal for _, h in settle_hist[lo:])

        def _out_of_budget() -> bool:
            """Out of time (`time_budget_s`), asked to stop (the web's Stop & analyze), at `max_species`, or
            settled (`_settled`)."""
            if stopped[0] is None:
                if deadline is not None and _time.monotonic() > deadline:
                    stopped[0] = "time budget"
                elif search_control.stop_requested():
                    stopped[0] = "stop requested"
                elif len(result.species) >= max_species:
                    stopped[0] = "max species"
                elif _settled():
                    stopped[0] = "settled"
            return stopped[0] is not None

        connect.stop_when = _out_of_budget
        if connect.end_keywords is None:
            connect.end_keywords = {"coordsys": "cart", "maxiter": int(maxiter)}
        cycle = int(pos["round"]) if saved is not None else 1
        rnd = cycle
        result.rounds.append({"round": cycle, "schedule": "async", "sources": [], "proposed": 0,
                              "new_species": [], "expanded_next": [], "generator_stats": []})
        pos.update(round=cycle, stage="async", ctx={}, current=None, inflight=None)
        _phase("cycle_start", round=cycle)
        resumed_waiting = {tuple(p) for ps in (saved or {}).get("thermo_wait", {}).values() for p in ps} if staged else set()

        def _start():
            if resumed_waiting:
                _resume_thermo()
            return _follow_up()

        connect(sorted(pending - resumed_waiting), _SpeciesNodes(), on_found=_found_async, relevant=_piece_relevant,
                on_pair_done=_pair_done_async, free_cache=free._cache if free is not None else None,
                start=_start if staged else _follow_up, on_drain=lambda: _follow_up(final=True))
        result.rounds[-1]["iced_pieces"] = len(connect.iced)
        # why it ended: "converged" (the kinetics asked for nothing more), "settled", or the budget that ran out
        result.rounds[-1]["stopped"] = stopped[0] or "converged"
        live_steer[0] = None    # the queue is closed: missing steering single points are computed here, not queued
        _emit(on_event, "phase", round=cycle, phase=f"ended: {result.rounds[-1]['stopped']}")
        # out of time, the end-of-run IRC checks below are skipped: the final kinetics rest on IRC-checked steps only
        # (F0007 smoke run: all the product went through one unchecked step, a conformer change's saddle 4.4 kcal/mol
        # below the seed)
        _kinetics_record([], verified_only=verify is not None and result.rounds[-1]["stopped"] in OUT_OF_TIME)
        _save(force=True)
        if checkpoint is not None:
            checkpoint(result)
        first, in_round = rounds + 1, False     # no rounds below
    else:
        first = int(pos["round"]) if saved is not None else 1
        in_round = saved is not None and pos["stage"] != "propose"   # cut off after its proposals
        if saved is not None:
            rnd = first
            _resume_connect()
    for rnd in range(first, rounds + 1):
        if in_round and rnd == first:
            n_edges_before, new_frontier = pos["ctx"]["n_edges_before"], pos["ctx"]["new_frontier"]
        else:
            if not frontier:
                break
            expanded.update(frontier)
            _phase("round_start", round=rnd, frontier=len(frontier))
            n_edges_before = len(result.edges)
            proposals, stats_all = [], []
            prefetched = _propose_structures_at_once(frontier, result, generator, generator_options, products_file,
                                                     view, max_products, workers, access_cutoff_kcal)
            for src in frontier:
                node = result.species[src].node
                coords = view.coords(node)
                gen = get_generator(generator) if products_file is None and is_named(generator) else None
                if view.region is not None and (gen is None or gen.kind == "structures"):
                    # QM/MM: a whole-molecule generator (or an imported one) works on
                    # the QM model -- QM atoms capped with link H, at the QM charge and
                    # spin -- and its products are put back into the environment.
                    model = view.region.model_structure(node.structure)
                    opts = dict(generator_options or {})
                    embedded = bool(opts.pop("embedded", False)) and gen is not None and gen.name == "nanoreactor"
                    if embedded:
                        # The nanoreactor's MD with QM/MM forces, the environment present
                        # all along: its products are whole systems.
                        from mepd.discovery.qmmm_reactor import qmmm_reactor_products

                        items, reactor_counts = qmmm_reactor_products(
                            node.structure, engine, view.region, max_products=max_products, on_event=on_event,
                            **{k: v for k, v in opts.items() if k != "md_method"})
                        for key, what in (("mm_changed", "changed a bond in the MM region"),
                                          ("boundary", "stretched a QM/MM cut bond")):
                            if reactor_counts[key]:
                                _emit(on_event, "warning", message=f"{reactor_counts[key]} QM/MM nanoreactor event(s) "
                                                                   f"{what}; not used as products")
                    elif gen is not None:
                        gen.check()
                        if gen.name in ("nanoreactor", "reactor", "collide") and "anchors" not in opts \
                                and view.region.links:
                            opts["anchors"] = ",".join(str(a) for a in nanoreactor_anchors(view.region))
                        items = gen.propose(model, max_products=max_products, options=opts)
                    elif products_file is not None:
                        from mepd.qcdata_structure_helpers import read_multiple_structure_from_file
                        items = read_multiple_structure_from_file(products_file, charge, mult) if src == 0 else []
                    else:
                        items = _import_generator(generator)(model, **dict(generator_options or {}))
                    # Products of the whole system (e.g. a products file made for it) go
                    # in as they are; products of the QM model are put back.
                    items = [s if not isinstance(s, (str, Path)) else _open_structure(s) for s in items]
                    whole = [s for s in items if len(s.symbols) == len(node.symbols)]
                    props = external_proposals(whole, node.structure, src) if whole else []
                    region_props, counts = _region_proposals(
                        view, node, src, [s for s in items if len(s.symbols) != len(node.symbols)])
                    props += region_props
                    stats = {(gen.name if gen is not None else "external"): len(props),
                             **({"broke_qmmm_boundary": counts["boundary"]} if counts["boundary"] else {})}
                    if counts["boundary"]:
                        _emit(on_event, "warning", message=f"{counts['boundary']} product(s) of the QM region broke a "
                                                           "QM/MM boundary bond (a link H stopped being a cap); dropped")
                elif gen is not None and gen.kind == "structures":   # e.g. crest-msreact: product geometries
                    if src in prefetched:
                        items = prefetched[src]
                    else:
                        gen.check()
                        items = gen.propose(node.structure, max_products=max_products,
                                            options=_generator_cutoff(generator, dict(generator_options or {}),
                                                                      access_cutoff_kcal,
                                                                      result.species[src]))
                    props = external_proposals(items, node.structure, src)
                    stats = {gen.name: len(props)}
                elif gen is not None:
                    props, stats = propose_products(
                        generator, symbols, coords, view.edges(node), options=generator_options, charge=charge,
                        multiplicity=mult, n_break=n_break, n_form=n_form, form_distance=form_distance,
                        max_products=max_products, allow_radicals=allow_radicals, allow_zwitterions=allow_zwitterions,
                        source=src,
                    )
                    props = view.keep(props)
                    _build_guesses(props, node, coords, live, workers, view)
                else:   # imported products, or a generator given by import path
                    if products_file is not None:  # an external tool's products of the seed
                        from mepd.qcdata_structure_helpers import read_multiple_structure_from_file
                        items = read_multiple_structure_from_file(products_file, charge, mult) if src == 0 else []
                    else:
                        items = _import_generator(generator)(node.structure, **dict(generator_options or {}))
                    props = external_proposals(items, node.structure, src)
                    stats = {"external": len(props)}
                stats_all.append({"source": src, **stats})
                proposals.extend(props)
            known = {s.smiles: k for k, s in enumerate(result.species) if s.smiles}
            for p in [p for p in proposals if p.smiles in known]:
                edge = ProposedEdge(p.source, p, "known_species", known[p.smiles], True)
                result.edges.append(edge)
                live.finish(edge, result.species)
            proposals = [p for p in proposals if p.smiles not in known]
            _phase("proposed", round=rnd, proposals=len(proposals))
            live.prepare(proposals, result.species)
            _phase("animations", round=rnd)
            for p in proposals:
                live.propose(p, result.species, frames=p.frames)
            _emit(on_event, "proposed", round=rnd, total=len(proposals))
            guesses = [StructureNode(structure=p.structure) for p in proposals]
            optimized = _optimize(engine, guesses, maxiter, on_event,
                                  on_start=lambda k: live.optimizing(proposals[k], result.species), fmax=loose_fmax)
            _phase("optimized", round=rnd, proposals=len(guesses))
            new_frontier = []
            for p, guess, opt in zip(proposals, guesses, optimized):
                edge, record = None, None
                if isinstance(opt, Exception):
                    edge = ProposedEdge(p.source, p, "failed", error=f"{type(opt).__name__}: {opt}")
                elif validate_minima is not None:
                    from mepd.elementarystep import validate_minimum_with_rescue

                    opt, record = validate_minimum_with_rescue(
                        opt, engine, frequency_cutoff=float(validate_minima.get("frequency_cutoff", -20.0)),
                        rescue_displacement=float(validate_minima.get("rescue_displacement", 0.3)),
                        label=f"proposal {p.label}")
                    if not record["is_minimum"]:
                        edge = ProposedEdge(p.source, p, "not_minimum", error=str(record.get("validation")))
                        result.rejected.append(opt.copy())
                if edge is None:
                    edge = _classify(p, guess, opt, record)
                result.edges.append(edge)
                live.finish(edge, result.species, product=None if isinstance(opt, Exception) else opt)
                if edge.outcome == "new_species" and result.species[edge.target].rel_energy_kcal <= energy_window_kcal:
                    new_frontier.append(edge.target)
            found = [e.target for e in result.edges if e.outcome == "new_species" and result.species[e.target].round == rnd]
            result.rounds.append({"round": rnd, "sources": frontier, "proposed": len(proposals),
                                  "new_species": found, "expanded_next": new_frontier, "generator_stats": stats_all})
            pos.update(round=rnd, stage="steer", current=None,
                       ctx={"n_edges_before": n_edges_before, "new_frontier": new_frontier, "done": []})
            _save(force=True)
        if steer == "access":
            new_frontier = _steer_by_access(result.edges[n_edges_before:])
            result.rounds[-1]["expanded_next"] = new_frontier
            result.rounds[-1]["new_species"] = [k for k, s in enumerate(result.species) if s.round == rnd and k]
        elif steer == "flux":
            new_frontier = _steer_by_flux(result.edges[n_edges_before:])
            result.rounds[-1]["expanded_next"] = new_frontier
            result.rounds[-1]["new_species"] = [k for k, s in enumerate(result.species) if s.round == rnd and k]
        frontier = new_frontier
        pos.update(round=rnd + 1, stage="propose", ctx={}, current=None)
        _save(force=True)
        if checkpoint is not None:
            checkpoint(result)   # a run cut off later keeps the rounds it finished
    # an async run that ran out of time, was stopped or reached max_species ends with what it has: these would run
    # on unbudgeted (F0007, 200 species at 1459 s of 1800: an hour more of whole channel searches)
    out_of_time = schedule == "async" and result.rounds and result.rounds[-1].get("stopped") in OUT_OF_TIME
    if steer == "access" and t_idx is not None and connect is not None and result.rounds and not out_of_time:
        # Searches towards the target that the last round's network opened up
        # would have joined the next round's queue: there is none, so run them now.
        from mepd.network_aware import accessibility

        rnd = result.rounds[-1]["round"]
        acc = accessibility(result.steps, [float(s.node.energy) for s in result.species], e0)
        attempts = _reroute_attempts(acc)
        if attempts:
            _connect(attempts)
            acc = accessibility(result.steps, [float(s.node.energy) for s in result.species], e0)
            _reroute(acc, attempts)
            _kinetics_record(attempts)
            result.rounds[-1]["final_reroute"] = [list(p) for p in attempts]
    if steer == "access" and verify is not None and result.rounds and not out_of_time:
        # the final prediction rests on IRC-checked steps only where it matters
        rnd = result.rounds[-1]["round"]
        if _verify_and_search(result.kinetics if result.kinetics is not None else _kinetics_record([])):
            _kinetics_record([])
            result.rounds[-1]["final_irc_check"] = True
    if steer == "access" and refine is not None and result.rounds and result.steps and not out_of_time:
        # steps the last round made relevant get their channel sampling too
        rnd = result.rounds[-1]["round"]
        if _refine_steps(result.kinetics if result.kinetics is not None else _kinetics_record([])):
            _kinetics_record([])
    if last_view:
        try:
            result.record = _final_record(*last_view[0])
        except Exception as exc:    # a record that can't be made never costs the run its result (said)
            result.record = {"error": f"{type(exc).__name__}: {exc}"}
            _emit(on_event, "warning", message=f"the run's record of its steps could not be made ({exc})")
    _save(force=True)
    live.close()
    if steer_pool[0] is not None:
        steer_pool[0].shutdown()
    return result
