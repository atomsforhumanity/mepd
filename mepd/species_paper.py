"""The channels paper's species test, for the search: `[path_min_inputs] species_test = "paper"`.

Jan, 2026-11-30: "Make it truly one test". The paper decides species with one test (its Section 2.2 and S2); the
search used mepd's own `mepd.compare.same_molecule`. With `species_test = "paper"` the search's own species
decisions go through this module instead: the IRC end labels of each step (mepd/irc_step.py), the route keys of
the splitter (mepd/splitter.py) and the route classification against --start / --end (mepd/channel_search.py).
Unset, nothing here runs and the search is mepd's as before.

The test is a port of the paper's code (repo playgroud/paper_channels, work/data/):
  - R16/lib16.py: the species test of mepd c0d8d17 (`compare`), readable on a forced bond graph; the three-valued
    bond rule (`rule_side`, `readings`); the fallback atom map with the fewest differing bonds (`min_edit`);
  - R16/conv16.py (= R14 species_convention.py): the convention, what the dataset's reaction SMILES can express
    ("any expressible element", `classify`, `cls_of`, `verdict`);
  - R16/pass16.py `screen_verdict` / `do_screen` (field "on"): the screen's verdict on one reaction (`reaction`),
    kept here so the tests can check the port against the paper's recorded screen.
With nothing forced, `compare` is c0d8d17's `compare_structures`: its stereo SMILES come from one canonical atom
order. This branch's `nodehelpers._stereo_smiles` also reads the graph's automorphic orders when E/Z marks appear,
which changed 35 of 59,426 sides of the screen; the paper's test does not, so neither does this module.

One comparison inside the search (`PaperTest.side`): `ref` is the species the search compares against (a piece
end, --start, --end; the paper's listed endpoint L), `cand` the structure being labelled (an IRC end; the paper's X).
  same       the paper's test says one species
  other      another species, firmly
  ambiguous  the bond rule or the convention cannot decide (the paper's "ambiguous"); the search reads it as
             "not the same species", as an ambiguous route step counts as failed (Section 2.2)
The steps, as the screen's `do_screen` takes them for one side:
  1. c0d8d17's comparison. Same: same.
  2. Heavy-atom graphs differ: the bond rule on the pairs bonded in one structure only, under an atom map
     (identity inside one search numbering; `min_edit` against --end, whose atom order is its own). A clear pair:
     other. A pair neither clear nor an artifact: ambiguous. All artifacts: the two one-graph readings, each
     taken on through step 3; they must agree, else ambiguous. No atom map: other (the plain verdict).
  3. Graphs equal, stereo SMILES differ: with the dataset's SMILES of that side (only against --start / --end,
     `species_smiles`), the convention's class of the side as it is (SAME: same; OTHER: other; else ambiguous).
     Without SMILES (any other species of the search): other, as the paper's IRC end checks (keeps16) read it.
     Stereo not comparable: ambiguous. Any other stereo difference: other.
Whole-reaction mirror images (the convention's reflected reading) need both ends of a route at once; a single
comparison does not see them, so the search takes the as-is reading only.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter
from typing import Optional

import numpy as np

#: OpenBabel's bonding tolerance (Angstrom): bonded when d <= r_i + r_j + TOL (then its cleanup rules)
TOL = 0.45
#: the bond rule: a pair is clear when it lies at least MARGIN inside the cutoff where bonded and MARGIN outside
#: where not (Angstrom); an ARTIFACT when its distance moves by less than MOVE between the two structures
MARGIN, MOVE = 0.3, 0.2
#: min_edit enumerates the heavy-atom permutations per element up to this many (lib16 / R15)
MIN_EDIT_CAP = 400000
READ = ("P as Q", "Q as P")
SIDES = ("start", "end")
#: the convention's classes (R12 valid_set.py): the same species, another species
SAME = {"same", "B", "C", "T", "MC"}
OTHER = {"A", "MA"}


# ------------------------------------------------------------------ structures
class St:
    """One structure as the paper's code reads it: symbols, coordinates (Angstrom), the node and its bond graph
    (OpenBabel through mepd), the bond set and mepd's own bond order (the order bonds go into RDKit)."""

    __slots__ = ("node", "sym", "X", "order", "E", "charge", "key")

    def __init__(self, node):
        from mepd.units import BOHR_TO_ANGSTROM

        self.node = node
        self.sym = [str(s) for s in node.structure.symbols]
        self.X = np.asarray(node.structure.geometry, dtype=float).reshape(len(self.sym), 3) * BOHR_TO_ANGSTROM
        graph = node.graph
        self.order = [(int(u), int(v)) for u, v in graph.edges()] if graph is not None else []
        self.E = frozenset(tuple(sorted(e)) for e in self.order)
        self.charge = int(node.structure.charge)
        self.key = (tuple(self.sym), np.asarray(node.structure.geometry, dtype=float).round(6).tobytes(), self.charge)

    def mirror(self) -> "St":
        """The mirror image (x -> -x), its graph read again (lib16 St.mirror)."""
        from qcdata import Structure

        from mepd.nodes.node import StructureNode

        s = self.node.structure
        g = np.asarray(s.geometry, dtype=float).reshape(len(self.sym), 3).copy()
        g[:, 0] *= -1
        return St(StructureNode(structure=Structure(symbols=list(self.sym), geometry=g, charge=s.charge,
                                                    multiplicity=s.multiplicity)))


def _rad(sym: str) -> float:
    from openbabel import openbabel as ob

    return float(ob.GetCovalentRad(ob.GetAtomicNum(sym)))


def cutoff(a: str, b: str) -> float:
    return _rad(a) + _rad(b) + TOL


# ------------------------------------------------------------------ perception (conv16.perceive_edges)
_PERCEIVED: dict = {}


def perceive(S: St, edges=None, bond_orders: bool = True):
    """conv16.perceive_edges: the species test's RDKit molecule of S on the bond set `edges` (None: its own graph,
    which is conv16.perceive_ob, the species test's own). Atoms in the canonical order of that graph (pynauty,
    coloured by element); bonds added in mepd's order (its own bonds that are kept, then the added ones sorted);
    bond orders by DetermineBondOrders, stereochemistry from 3D. Returns (mol, order, with_orders)."""
    import pynauty
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    want = S.E if edges is None else frozenset(tuple(sorted(e)) for e in edges)
    key = (S.key, want, bool(bond_orders))
    if key in _PERCEIVED:
        mol, order, with_orders = _PERCEIVED[key]
        return Chem.Mol(mol), list(order), with_orders
    ordered = [e for e in S.order if tuple(sorted(e)) in want]
    ordered += sorted(want - {tuple(sorted(e)) for e in S.order})
    n = len(S.sym)
    adj = {i: [] for i in range(n)}
    for u, v in ordered:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))
    by: dict = {}
    for i, x in enumerate(S.sym):
        by.setdefault(x, set()).add(i)
    order = [int(i) for i in pynauty.canon_label(pynauty.Graph(n, adjacency_dict=adj, vertex_coloring=[by[x] for x in sorted(by)]))]
    where = {old: new for new, old in enumerate(order)}
    mol = Chem.RWMol()
    for i in order:
        mol.AddAtom(Chem.Atom(str(S.sym[i])))
    for u, v in ordered:
        mol.AddBond(where[int(u)], where[int(v)], Chem.BondType.SINGLE)
    conf = Chem.Conformer(n)
    for k, (x, y, z) in enumerate(S.X[order]):
        conf.SetAtomPosition(k, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    with_orders = False
    if bond_orders:
        trial = Chem.Mol(mol)
        try:
            rdDetermineBonds.DetermineBondOrders(trial, charge=S.charge)
            mol, with_orders = trial, True
        except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
            raise
        except Exception:  # noqa: BLE001
            pass
    mol = Chem.Mol(mol)
    if not with_orders:
        for a in mol.GetAtoms():
            a.SetNoImplicit(True)
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    Chem.AssignStereochemistryFrom3D(mol)
    if len(_PERCEIVED) > 50000:
        _PERCEIVED.clear()
    _PERCEIVED[key] = (Chem.Mol(mol), tuple(order), with_orders)
    return mol, order, with_orders


def stereo_smiles(S: St, edges=None, bond_orders: bool = True, *, own: bool = False) -> tuple:
    """(isomeric SMILES, bond orders assigned). `own`: as c0d8d17's nodehelpers._stereo_smiles (the same molecule,
    then its unresolvable metal stereo tags cleared); else as lib16's forced-graph smiles."""
    from rdkit import Chem

    mol, _, with_orders = perceive(S, edges, bond_orders)
    if own:
        from mepd.nodes.nodehelpers import _clear_unresolvable_metal_stereo

        _clear_unresolvable_metal_stereo(mol)
    return Chem.MolToSmiles(mol), with_orders


# ------------------------------------------------------------------ the species test of c0d8d17, forced graphs
def heavy_graph(sym, E):
    """lib16.heavy_graph: heavy atoms labelled (element, number of H), heavy-heavy bonds."""
    import networkx as nx

    g = nx.Graph()
    nh = Counter()
    for u, v in E:
        if sym[u] == "H" and sym[v] != "H":
            nh[v] += 1
        elif sym[v] == "H" and sym[u] != "H":
            nh[u] += 1
    for i, s in enumerate(sym):
        if s != "H":
            g.add_node(i, el=(s, nh[i]))
    g.add_edges_from((u, v) for u, v in E if sym[u] != "H" and sym[v] != "H")
    return g


def iso_heavy(symA, EA, symB, EB) -> bool:
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    return nx.is_isomorphic(heavy_graph(symA, EA), heavy_graph(symB, EB), node_match=iso.categorical_node_match("el", None))


def _compare_own(A: St, B: St):
    """mepd c0d8d17 compare_structures(A, B) (metal-ligand contacts counted, its default): heavy-atom bond graphs
    (mepd's isomorphism), stereo SMILES from one canonical order, the small-ring trans-alkene count, then
    OpenBabel's second opinion when RDKit cannot decide."""
    from mepd.compare import Comparison, _second_opinion
    from mepd.nodes.nodehelpers import _n_trans_small_ring_alkenes

    a, b = A.node, B.node
    if getattr(a, "graph", None) is None or getattr(b, "graph", None) is None:
        return Comparison(graph=False, stereo=None, reason="a structure has no bond graph")
    if not a.graph.remove_Hs().is_bond_isomorphic_to(b.graph.remove_Hs()):
        return Comparison(graph=False, stereo=None, reason="heavy-atom bond graphs differ")
    if max(len(A.sym), len(B.sym)) >= 100:
        return Comparison(graph=True, stereo=None, reason="100+ atoms: stereo SMILES are not built")
    c = None
    try:
        (sa, oa), (sb, ob_) = stereo_smiles(A, own=True), stereo_smiles(B, own=True)
    except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
        raise
    except Exception as exc:  # noqa: BLE001
        c = Comparison(graph=True, stereo=None, reason=f"stereo SMILES failed: {type(exc).__name__}: {exc}"[:300])
    if c is None and not (oa and ob_):
        which = " and ".join(n for n, ok in (("first", oa), ("second", ob_)) if not ok)
        try:
            ta, tb = stereo_smiles(A, None, False, own=True)[0], stereo_smiles(B, None, False, own=True)[0]
        except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
            raise
        except Exception:  # noqa: BLE001
            ta = tb = None
        if ta is not None and ta != tb:
            return Comparison(graph=True, stereo=False, smiles=(ta, tb), bond_orders=(oa, ob_),
                              reason="different without bond orders")
        c = Comparison(graph=True, stereo=None, smiles=(sa, sb), bond_orders=(oa, ob_),
                       reason=f"bond orders could not be assigned for the {which} structure: E/Z not compared")
    elif c is None and sa != sb:
        return Comparison(graph=True, stereo=False, smiles=(sa, sb), bond_orders=(oa, ob_), reason="stereo SMILES differ")
    elif c is None:
        na, nb = _n_trans_small_ring_alkenes(a), _n_trans_small_ring_alkenes(b)
        if na is None or nb is None:
            c = Comparison(graph=True, stereo=None, smiles=(sa, sb), bond_orders=(oa, ob_),
                           reason="small-ring trans-alkene count could not be perceived")
        elif na != nb:
            return Comparison(graph=True, stereo=False, smiles=(sa, sb), bond_orders=(oa, ob_),
                              reason=f"small-ring trans alkenes differ ({na} vs {nb})")
        else:
            return Comparison(graph=True, stereo=True, smiles=(sa, sb), bond_orders=(oa, ob_), reason="same")
    if c.stereo is None and max(len(A.sym), len(B.sym)) < 100:
        c = _second_opinion(c, a, b)
    return c


def compare(A: St, B: St, EA=None, EB=None, one_graph: bool = True):
    """lib16.compare: c0d8d17's compare_structures(A, B), with A read on bond set EA and B on EB (None: its own
    graph). With nothing forced it is c0d8d17's function (`_compare_own`); with a forced graph its _compare_rdkit
    line for line on the given graphs, and OpenBabel's second opinion reads the same forced graphs (one_graph)."""
    from mepd.compare import Comparison, _second_opinion
    from mepd.nodes.nodehelpers import _n_trans_small_ring_alkenes

    if EA is None and EB is None:
        return _compare_own(A, B)
    EA = A.E if EA is None else EA
    EB = B.E if EB is None else EB
    if not iso_heavy(A.sym, EA, B.sym, EB):
        return Comparison(graph=False, stereo=None, reason="heavy-atom bond graphs differ")
    if max(len(A.sym), len(B.sym)) >= 100:
        return Comparison(graph=True, stereo=None, reason="100+ atoms: stereo SMILES are not built")
    c = None
    try:
        (sa, oa), (sb, ob_) = stereo_smiles(A, EA), stereo_smiles(B, EB)
    except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
        raise
    except Exception as exc:  # noqa: BLE001
        c = Comparison(graph=True, stereo=None, reason=f"stereo SMILES failed: {type(exc).__name__}: {exc}"[:300])
    if c is None and not (oa and ob_):
        which = " and ".join(n for n, ok in (("first", oa), ("second", ob_)) if not ok)
        try:
            ta, tb = stereo_smiles(A, EA, False)[0], stereo_smiles(B, EB, False)[0]
        except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
            raise
        except Exception:  # noqa: BLE001
            ta = tb = None
        if ta is not None and ta != tb:
            return Comparison(graph=True, stereo=False, smiles=(ta, tb), bond_orders=(oa, ob_),
                              reason="different without bond orders")
        c = Comparison(graph=True, stereo=None, smiles=(sa, sb), bond_orders=(oa, ob_),
                       reason=f"bond orders could not be assigned for the {which} structure: E/Z not compared")
    elif c is None and sa != sb:
        return Comparison(graph=True, stereo=False, smiles=(sa, sb), bond_orders=(oa, ob_), reason="stereo SMILES differ")
    elif c is None:
        na, nb = _n_trans_small_ring_alkenes(A.node), _n_trans_small_ring_alkenes(B.node)
        if na is None or nb is None:
            c = Comparison(graph=True, stereo=None, smiles=(sa, sb), bond_orders=(oa, ob_),
                           reason="small-ring trans-alkene count could not be perceived")
        elif na != nb:
            return Comparison(graph=True, stereo=False, smiles=(sa, sb), bond_orders=(oa, ob_),
                              reason=f"small-ring trans alkenes differ ({na} vs {nb})")
        else:
            return Comparison(graph=True, stereo=True, smiles=(sa, sb), bond_orders=(oa, ob_), reason="same")
    if c.stereo is None and max(len(A.sym), len(B.sym)) < 100:
        c = _second_opinion_one_graph(c, A, EA, B, EB) if one_graph else _second_opinion(c, A.node, B.node)
    return c


def _ob_bond_order(S: St) -> list:
    from openbabel import openbabel as ob

    conv = ob.OBConversion()
    conv.SetInFormat("xyz")
    m = ob.OBMol()
    conv.ReadString(m, S.node.structure.to_xyz())
    return [tuple(sorted((b.GetBeginAtomIdx() - 1, b.GetEndAtomIdx() - 1))) for b in ob.OBMolBondIter(m)]


def ob_smiles(S: St, E) -> str:
    """lib16.ob_smiles: OpenBabel's canonical isomeric SMILES of S on the bond set E (its own bonds that are kept,
    in its order, then the added ones sorted; bond orders by PerceiveBondOrders)."""
    from openbabel import openbabel as ob

    want = {tuple(sorted(e)) for e in E}
    base = _ob_bond_order(S)
    edges = [e for e in base if e in want] + sorted(want - set(base))
    conv = ob.OBConversion()
    conv.SetInAndOutFormats("xyz", "can")
    conv.AddOption("b", ob.OBConversion.INOPTIONS)
    m = ob.OBMol()
    conv.ReadString(m, S.node.structure.to_xyz())
    m.BeginModify()
    for i, j in edges:
        m.AddBond(i + 1, j + 1, 1)
    m.PerceiveBondOrders()
    m.EndModify()
    return conv.WriteString(m).split()[0]


def _second_opinion_one_graph(c, A: St, EA, B: St, EB):
    """lib16.second_opinion_one_graph: mepd.compare._second_opinion with OpenBabel reading the forced graphs."""
    from mepd.compare import Comparison

    try:
        oa, ob_ = ob_smiles(A, EA), ob_smiles(B, EB)
    except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
        raise
    except Exception as exc:  # noqa: BLE001
        return Comparison(c.graph, None, c.smiles, c.bond_orders, f"{c.reason}; OpenBabel failed: {type(exc).__name__}")
    if oa == ob_:
        return Comparison(c.graph, True, (oa, ob_), c.bond_orders, f"{c.reason}; OpenBabel stereo SMILES agree",
                          method="openbabel")
    return Comparison(c.graph, None, c.smiles, c.bond_orders,
                      f"{c.reason}; OpenBabel stereo SMILES differ ({oa} vs {ob_}), not decisive")


def state(c) -> str:
    """R8 common.state: same / stereo / undet / graph."""
    if not c.graph:
        return "graph"
    return {True: "same", False: "stereo", None: "undet"}[c.stereo]


# ------------------------------------------------------------------ the bond rule (lib16)
def mapped(E, pi) -> frozenset:
    return frozenset(tuple(sorted((pi[u], pi[v]))) for u, v in E)


def near_cutoff(S: St) -> bool:
    """Whether S has an atom pair the bond rule could find not clear: bonded within MARGIN of the cutoff, or not
    bonded at less than MARGIN outside it (inside it included: a pair OpenBabel's cleanup deleted). When neither
    of two structures has one, every pair bonded in only one of them is clear under any atom map."""
    n = len(S.sym)
    i, j = np.triu_indices(n, 1)
    d = np.linalg.norm(S.X[i] - S.X[j], axis=1)
    c = np.array([cutoff(S.sym[a], S.sym[b]) for a, b in zip(i, j)])
    bonded = np.array([(int(a), int(b)) in S.E for a, b in zip(i, j)], dtype=bool)
    return bool(np.any(bonded & (d > c - MARGIN)) or np.any(~bonded & (d < c + MARGIN)))


def rule_side(P: St, Q: St, pi: dict) -> dict:
    """lib16.rule_side: the pairs bonded in one of P (own numbering) and Q (numbering of pi's image) only, and the
    side's state: "firm" (a clear pair), "undecided" (a pair neither clear nor an artifact) or "artifact" (all
    pairs artifacts). A pair inside the cutoff but not bonded (deleted by OpenBabel's cleanup, or closer than
    0.4 A) is never clear."""
    inv = {v: u for u, v in pi.items()}
    EPq = mapped(P.E, pi)
    pairs = []
    for (a, b) in sorted(EPq ^ Q.E):
        i, j = inv[a], inv[b]
        dP = float(np.linalg.norm(P.X[i] - P.X[j]))
        dQ = float(np.linalg.norm(Q.X[a] - Q.X[b]))
        c = cutoff(Q.sym[a], Q.sym[b])
        inP = (a, b) in EPq
        d_b, d_n = (dP, dQ) if inP else (dQ, dP)                     # where bonded, where not
        why = []
        if c - d_b < MARGIN:
            why.append("long bond")
        if d_n < c:
            why.append("deleted by cleanup")
        elif d_n - c < MARGIN:
            why.append("close contact")
        clear = not why
        pairs.append(dict(el="-".join(sorted((Q.sym[a], Q.sym[b]))), p=[i, j], q=[a, b],
                          bonded_in="P" if inP else "Q", dP=round(dP, 4), dQ=round(dQ, 4), cutoff=round(c, 3),
                          clear=clear, artifact=(not clear) and abs(dP - dQ) < MOVE, why=why))
    if any(p["clear"] for p in pairs):
        st = "firm"
    elif any(not p["artifact"] for p in pairs):
        st = "undecided"
    else:
        st = "artifact"
    return dict(state=st, pairs=pairs)


def readings(P: St, Q: St, rs: dict) -> dict:
    """lib16.readings: the two one-graph readings of an all-artifact side, {"P as Q": (EP', None), "Q as P": (None, EQ')}."""
    EP, EQ = set(P.E), set(Q.E)
    for p in rs["pairs"]:
        (EP.add if p["bonded_in"] == "Q" else EP.discard)(tuple(sorted(p["p"])))    # P takes Q's state
        (EQ.add if p["bonded_in"] == "P" else EQ.discard)(tuple(sorted(p["q"])))    # Q takes P's state
    return {"P as Q": (frozenset(EP), None), "Q as P": (None, frozenset(EQ))}


def _kabsch(A, B) -> float:
    A = A - A.mean(0)
    B = B - B.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    return float(np.sqrt(max((A ** 2).sum() + (B ** 2).sum() - 2 * S.sum(), 0.0) / len(A)))   # mirror allowed


def min_edit(P: St, Q: St) -> Optional[dict]:
    """lib16.min_edit (R15 verbatim): the atom map P -> Q with the fewest differing bonds (heavy-atom permutations
    within each element, hydrogens assigned by their heavy atom), ties by the best heavy-atom fit. None when the
    elements differ or the permutations exceed MIN_EDIT_CAP."""
    from scipy.optimize import linear_sum_assignment

    symL, EL, symG, EG, XL_, XG_ = P.sym, P.E, Q.sym, Q.E, P.X, Q.X
    n = len(symL)
    if n != len(symG):
        return None
    hL = [i for i in range(n) if symL[i] != "H"]
    hG = [i for i in range(n) if symG[i] != "H"]
    if sorted(symL[i] for i in hL) != sorted(symG[i] for i in hG) or symL.count("H") != symG.count("H"):
        return None
    els = sorted({symL[i] for i in hL})
    pos = {i: k for k, i in enumerate(hL)}
    AL = np.zeros((len(hL), len(hL)), np.int8)
    AG = np.zeros((len(hG), len(hG)), np.int8)
    posG = {i: k for k, i in enumerate(hG)}
    for u, v in EL:
        if u in pos and v in pos:
            AL[pos[u], pos[v]] = AL[pos[v], pos[u]] = 1
    for u, v in EG:
        if u in posG and v in posG:
            AG[posG[u], posG[v]] = AG[posG[v], posG[u]] = 1
    attL = {i: [j for e in EL if i in e for j in e if j != i] for i in range(n) if symL[i] == "H"}
    attG = {i: [j for e in EG if i in e for j in e if j != i] for i in range(n) if symG[i] == "H"}
    nhL = np.array([sum(1 for h, a in attL.items() if a and a[0] == i) for i in hL])
    nhG = np.array([sum(1 for h, a in attG.items() if a and a[0] == i) for i in hG])
    slotsL = {e: [pos[i] for i in hL if symL[i] == e] for e in els}
    atomsG = {e: [posG[i] for i in hG if symG[i] == e] for e in els}
    total = 1
    for e in els:
        total *= int(np.prod(range(1, len(atomsG[e]) + 1)))
    if total > MIN_EDIT_CAP:
        return None
    per = [list(itertools.permutations(atomsG[e])) for e in els]
    P_ = np.zeros((total, len(hL)), np.int16)
    for r, combo in enumerate(itertools.product(*per)):
        for e, perm in zip(els, combo):
            P_[r, slotsL[e]] = perm
    cost = (np.abs(AL[None].astype(np.int16) - AG[P_[:, :, None], P_[:, None, :]]).sum((1, 2)) // 2
            + np.abs(nhL[None] - nhG[P_]).sum(1))
    best = None
    for r in np.nonzero(cost <= cost.min() + 2)[0]:
        pi = {hL[k]: hG[int(P_[r, k])] for k in range(len(hL))}
        HL, HG = sorted(attL), sorted(attG)
        lab = lambda a, f: ("none",) if not a else (("H",) if f[a[0]] == "H" else ("X", a[0]))  # noqa: E731
        M = np.zeros((len(HL), len(HG)))
        for x, h in enumerate(HL):
            la = lab(attL[h], symL)
            la = (la[0], pi[la[1]]) if la[0] == "X" else la
            for y, hh in enumerate(HG):
                M[x, y] = 0 if la == lab(attG[hh], symG) else 2
        ri, ci = linear_sum_assignment(M)
        for x, y in zip(ri, ci):
            pi[HL[x]] = HG[y]
        c = len(mapped(EL, pi) ^ EG)
        fit = _kabsch(XL_[hL], XG_[[pi[i] for i in hL]]) if len(hL) > 2 else 0.0
        if best is None or c < best[0]:
            best = (c, fit, dict(pi))
        elif c == best[0] and fit < best[1]:
            best = (c, fit, dict(pi))
    return best[2]


# ------------------------------------------------------------------ the convention (conv16 = R14 species_convention)
def classes(mol):
    """Canonical ranks of the bare connectivity graph (ties kept)."""
    from rdkit import Chem

    m = Chem.RWMol()
    for a in mol.GetAtoms():
        b = Chem.Atom(a.GetSymbol())
        b.SetNoImplicit(True)
        m.AddAtom(b)
    for b in mol.GetBonds():
        m.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    m = m.GetMol()
    m.UpdatePropertyCache(strict=False)
    r = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    sig = sorted((r[a.GetIdx()], a.GetSymbol(), a.GetDegree()) for a in m.GetAtoms())
    return r, sig


def _dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def geom_config(mol, r, a, b):
    """cis / trans of the highest-class neighbour on each end of bond a-b; None if an end has no other neighbour or
    two top neighbours of the same class."""
    P = mol.GetConformer().GetPositions()
    ref = []
    for x, y in ((a, b), (b, a)):
        nb = sorted((r[n.GetIdx()], n.GetIdx()) for n in mol.GetAtomWithIdx(x).GetNeighbors() if n.GetIdx() != y)
        if not nb or (len(nb) > 1 and nb[-1][0] == nb[-2][0]):
            return None
        ref.append(nb[-1][1])
    return "cis" if abs(_dihedral(P[ref[0]], P[a], P[b], P[ref[1]])) < 90 else "trans"


def elements(mol, r):
    """Perceived stereo elements of one structure: bonds {key: [(a1, a2)]}, centres {key: Counter(R/S)}."""
    from rdkit import Chem

    eb, ec = {}, {}
    for b in mol.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            eb.setdefault(tuple(sorted((r[a1], r[a2]))), []).append((a1, a2))
    for a in mol.GetAtoms():
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            ec.setdefault(r[a.GetIdx()], Counter())[a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else str(a.GetChiralTag())] += 1
    return eb, ec


def bond_configs(mol, r, key) -> Counter:
    c = Counter()
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if tuple(sorted((r[a1], r[a2]))) == key:
            c[geom_config(mol, r, a1, a2)] += 1
    return c


_AMIDE = "[#6,#15,#16](=[O,S,N,P])-[#7]"
_ACID = "[#6,#15,#16](=[O,S,N,P])-[O,S]"


def dataset_side(smiles: str):
    from rdkit import Chem

    p = Chem.SmilesParserParams()
    p.removeHs = False
    m = Chem.MolFromSmiles(smiles, p)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return m


def lookup_bond(D, rD, key) -> list:
    """How the dataset's SMILES writes the bond(s) of this class pair."""
    from rdkit import Chem

    pot = {e.centeredOn for e in Chem.FindPotentialStereo(D, cleanIt=False, flagPossible=True) if str(e.type) == "Bond_Double"}
    amide = {tuple(sorted((m[0], m[2]))) for m in D.GetSubstructMatches(Chem.MolFromSmarts(_AMIDE))}
    acid = {tuple(sorted((m[0], m[2]))) for m in D.GetSubstructMatches(Chem.MolFromSmarts(_ACID))}
    out = set()
    for b in D.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if tuple(sorted((rD[a1], rD[a2]))) != key:
            continue
        if b.GetIsAromatic():
            out.add("double bond in D, not stereo-capable (aromatic)")
        elif b.GetBondType() == Chem.BondType.DOUBLE:
            out.add("double bond in the dataset's SMILES" if b.GetIdx() in pot else "double bond in D, not stereo-capable")
        elif b.GetBondType() == Chem.BondType.TRIPLE:
            out.add("triple bond in D")
        else:
            k = tuple(sorted((a1, a2)))
            out.add("single bond with resonance (amide type)" if k in amide else
                    "single bond with resonance (acid, ester or thioacid type)" if k in acid
                    else "single bond with resonance (other conjugated)" if b.GetIsConjugated() else "plain single bond")
    return sorted(out) or ["bond not in D"]


def lookup_centre(D, rD, key) -> str:
    from rdkit import Chem

    pot = {e.centeredOn for e in Chem.FindPotentialStereo(D, cleanIt=False, flagPossible=True) if str(e.type) == "Atom_Tetrahedral"}
    idx = [a.GetIdx() for a in D.GetAtoms() if rD[a.GetIdx()] == key]
    return "stereocentre in the dataset's SMILES" if any(i in pot for i in idx) else "not a stereocentre in the dataset's SMILES"


def smiles_variants(mol) -> tuple:
    """(full stereo SMILES, without double-bond stereo, without tetrahedral stereo, without any stereo)."""
    from rdkit import Chem

    def strip(bonds, centres):
        m = Chem.Mol(mol)
        if bonds:
            for b in m.GetBonds():
                b.SetStereo(Chem.BondStereo.STEREONONE)
                b.SetBondDir(Chem.BondDir.NONE)
        if centres:
            for a in m.GetAtoms():
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return Chem.MolToSmiles(m)
    return Chem.MolToSmiles(mol), strip(True, False), strip(False, True), strip(True, True)


def is_mirror(mL, mX) -> bool:
    """X = L with all tetrahedral centres of one or more whole molecules inverted."""
    from rdkit import Chem

    fx = Counter(Chem.MolToSmiles(f) for f in Chem.GetMolFrags(mX, asMols=True, sanitizeFrags=False))
    fl = list(Chem.GetMolFrags(mL, asMols=True, sanitizeFrags=False))
    want = Counter(fx)
    changed = False
    for f in fl:
        s = Chem.MolToSmiles(f)
        if want[s] > 0:
            want[s] -= 1
            continue
        g = Chem.Mol(f)
        for a in g.GetAtoms():
            a.InvertChirality()
        s2 = Chem.MolToSmiles(g)
        if want[s2] > 0:
            want[s2] -= 1
            changed = True
        else:
            return False
    return changed


def clear_nontet(mol):
    from rdkit import Chem

    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        if a.GetChiralTag() not in (Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return m


def classify(L: St, X: St, d_smiles: str, EL=None, EX=None) -> dict:
    """conv16.classify (R11 stereo_elements.classify): the convention's class of X against L, with L and X read on
    the bond sets EL and EX (None: their own)."""
    from rdkit import Chem

    out = dict(cls="U", note="", kind="", elements="")
    try:
        mL, _, oL = perceive(L, EL)
        mX, _, oX = perceive(X, EX)
    except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
        raise
    except Exception as exc:  # noqa: BLE001
        out["note"] = f"perception failed: {type(exc).__name__}"
        return out
    sL, sX = smiles_variants(mL), smiles_variants(mX)
    out["smiles_L"], out["smiles_X"] = sL[0], sX[0]
    out["bond_orders_assigned"] = f"{int(oL)}{int(oX)}"
    if sL[0] == sX[0]:
        out["cls"] = "same"
        out["note"] = "the two stereo SMILES are equal"
        return out
    out["kind"] = ("no stereo element (written bond orders differ)" if sL[3] != sX[3] else
                   "E/Z only" if sL[1] == sX[1] else "tetrahedral only" if sL[2] == sX[2] else "E/Z and tetrahedral")
    D = dataset_side(d_smiles)
    if D is None:
        out["note"] = "dataset SMILES not parsed"
        return out
    (rL, gL), (rX, gX), (rD, gD) = classes(mL), classes(mX), classes(D)
    if gL != gX:
        out["note"] = "connectivity of L and X differ (with hydrogens)"
        return out
    if sL[3] != sX[3]:
        out["cls"] = "N"

    def mirror_centres():
        if gD != gL:
            return "graphs of SMILES and geometry differ"
        _, ecL = elements(mL, rL)
        _, ecX = elements(mX, rX)
        w = {lookup_centre(D, rD, k) for k in set(ecL) | set(ecX) if ecL.get(k, Counter()) != ecX.get(k, Counter())}
        return ("stereocentre in the dataset's SMILES" if "stereocentre in the dataset's SMILES" in w else
                "not a stereocentre in the dataset's SMILES" if w else "no centre with a differing label")
    if is_mirror(mL, mX):
        out["cls"] = "M"
        out["note"] = "mirror image of one or more molecules"
        out["mirror_centre"] = mirror_centres()
        return out
    cL, cX = clear_nontet(mL), clear_nontet(mX)
    nontet_only = Chem.MolToSmiles(cL) == Chem.MolToSmiles(cX)
    if not nontet_only and is_mirror(cL, cX):
        out["cls"] = "M"
        out["note"] = "mirror image of one or more molecules (and marks at a 5- or 6-coordinate atom)"
        out["mirror_centre"] = mirror_centres()
        return out
    if nontet_only:
        out["cls"] = "T"
        out["note"] = "only the marks at a five- or six-coordinate atom differ"
        return out
    if gD != gL:
        out["note"] = "connectivity of the dataset's SMILES and of the geometry differ"
        return out
    ebL, ecL = elements(mL, rL)
    ebX, ecX = elements(mX, rX)
    found = []
    for key in sorted(set(ebL) | set(ebX)):
        if bond_configs(mL, rL, key) != bond_configs(mX, rX, key):
            found += [("bond", w) for w in lookup_bond(D, rD, key)]
    for key in sorted(set(ecL) | set(ecX)):
        if ecL.get(key, Counter()) != ecX.get(key, Counter()):
            found.append(("centre", lookup_centre(D, rD, key)))
    out["elements"] = json.dumps(sorted(set(found)))
    names = {w for _, w in found}
    if names & {"double bond in the dataset's SMILES", "stereocentre in the dataset's SMILES"}:
        out["cls"] = "A"
    elif any(w.startswith("single bond with resonance") for w in names):
        out["cls"] = "B"
    elif names:
        out["cls"] = "C"
    elif out["cls"] != "N":
        out["cls"] = "N"
        out["note"] = "SMILES differ but no element differs by geometry"
    return out


def cls_of(L: St, X: St, d: str, EL=None, EX=None) -> str:
    """R12 valid_set.py cls_of: class of one side, M split into MA (a centre the SMILES can mark) and MC."""
    try:
        c = classify(L, X, d, EL, EX)
    except OSError:  # the machine's (a full disk or quota), not the chemistry's: never a verdict
        raise
    except Exception:  # noqa: BLE001
        return "U"
    k = c["cls"]
    if k == "M":
        k = "MA" if c.get("mirror_centre") == "stereocentre in the dataset's SMILES" else "MC"
    return k if k in ("A", "MA", "B", "C", "T", "MC", "N", "same") else "U"


def verdict(classes_) -> str:
    if all(k in SAME for k in classes_):
        return "listed"
    if any(k in OTHER for k in classes_):
        return "other"
    return "undecided"


# ------------------------------------------------------------------ the screen's verdict on one reaction (pass16)
def screen_verdict(L: dict, X: dict, comps: dict, ug: set, forced: dict, smiles: str) -> tuple:
    """pass16.screen_verdict: R14 benchmark._decide + the convention's judge (R12 valid-set rule), with sides the
    rule left undecided (ug) and forced graphs. Returns (verdict, detail)."""
    matched = {s: bool(comps[s].graph and comps[s].stereo is True) for s in SIDES}
    if all(matched.values()):
        return "pass", dict(how="species test")
    failing = [s for s in SIDES if not matched[s]]
    for s in failing:
        if s not in ug and not (comps[s].graph and comps[s].reason == "stereo SMILES differ"):
            return "fail", dict(how="species test", side=s, reason=comps[s].reason[:120])
    if not smiles or ">>" not in smiles:
        return "fail", dict(how="no SMILES")
    d = dict(zip(SIDES, smiles.split(">>")))
    as_is, refl = {}, {}
    for s in SIDES:
        EL, EX = forced.get(s, (None, None))
        as_is[s] = ("Ug" if s in ug else cls_of(L[s], X[s], d[s], EL, EX)) if s in failing else "same"
        refl[s] = "U" if s in ug else cls_of(L[s], X[s].mirror(), d[s], EL, EX)
    v_id, v_rf = verdict(as_is.values()), verdict(refl.values())
    final = "listed" if "listed" in (v_id, v_rf) else "other" if (v_id, v_rf) == ("other", "other") else "undecided"
    return {"listed": "pass", "other": "fail", "undecided": "undecided"}[final], dict(how="convention", as_is=as_is,
                                                                                      reflected=refl)


def orient(first: St, last: St, L_start: St, L_end: St) -> tuple:
    """mepd.connects([first, last], L_start, L_end) with c0d8d17's comparison: (reversed, {side: Comparison})."""
    side = lambda c: c.same  # noqa: E731
    fwd = (compare(first, L_start), compare(last, L_end))
    if all(side(c) for c in fwd):
        return False, dict(zip(SIDES, fwd))
    rev = (compare(last, L_start), compare(first, L_end))
    score = lambda cs: (sum(side(c) for c in cs), sum(c.graph for c in cs))  # noqa: E731
    if score(rev) > score(fwd):
        return True, dict(zip(SIDES, rev))
    return False, dict(zip(SIDES, fwd))


def reaction(L_start: St, L_end: St, first: St, last: St, smiles: str, maps: Optional[dict] = None) -> dict:
    """pass16.do_screen's species verdicts on one reaction: the listed endpoints L against the two minimized IRC
    ends; "off" (no bond rule) and "on" (the paper's test), each "pass" | "fail" | "undecided". `maps`: per side
    the atom map L -> X (dict or list) for a side whose graphs differ (the screen used the dataset's numbering);
    a side without one gets min_edit's."""
    L = {"start": L_start, "end": L_end}
    rev, comps = orient(first, last, L_start, L_end)
    X = dict(zip(SIDES, (last, first) if rev else (first, last)))
    out = {"reversed": rev, "side_off": {s: dict(graph=bool(comps[s].graph), stereo=comps[s].stereo,
                                                    reason=comps[s].reason[:160]) for s in SIDES}}
    v_off, det_off = screen_verdict(L, X, comps, set(), {}, smiles)
    out.update(off=v_off, off_detail=det_off)
    rs = {}
    for s in SIDES:
        if not comps[s].graph:
            if len(L[s].sym) != len(X[s].sym):
                rs[s] = dict(state="import")
                continue
            pi = (maps or {}).get(s)
            if isinstance(pi, (list, tuple)):
                pi = {k: int(v) for k, v in enumerate(pi)}
            elif pi is None:
                pi = min_edit(L[s], X[s])
            elif pi == "none":                     # the screen found no map for this side
                pi = None
            rs[s] = dict(state="no map") if pi is None else rule_side(L[s], X[s], pi)
    out["rule"] = {s: r["state"] for s, r in rs.items()}
    ug = {s for s, r in rs.items() if r["state"] == "undecided"}
    art = {s for s, r in rs.items() if r["state"] == "artifact"}
    if not ug and not art:
        out["on"] = v_off
        return out
    vk = {}
    for k in READ:
        cmp_k, forced = dict(comps), {}
        for s in art:
            EL, EX = readings(L[s], X[s], rs[s])[k]
            forced[s] = (EL, EX)
            cmp_k[s] = compare(L[s], X[s], EL, EX, one_graph=True)
        vk[k] = screen_verdict(L, X, cmp_k, ug, forced, smiles)[0]
    out["readings"] = vk
    out["on"] = vk[READ[0]] if vk[READ[0]] == vk[READ[1]] else "undecided"
    return out


# ------------------------------------------------------------------ inside the search
def _after_graph(c, L: St, X: St, d: Optional[str], EL=None, EX=None) -> tuple:
    """One side of screen_verdict, as-is orientation, once the graphs match (or were read with one graph)."""
    if c.graph and c.stereo is True:
        return "same", "species test"
    if not c.graph:
        return "other", "graphs differ"
    if c.reason == "stereo SMILES differ" and d:
        k = cls_of(L, X, d, EL, EX)
        return ("same" if k in SAME else "other" if k in OTHER else "ambiguous"), f"convention {k}"
    if c.stereo is None:
        return "ambiguous", "stereochemistry not comparable"
    return "other", c.reason[:80]


class PaperTest:
    """The paper's species test as the search asks it. `smiles`: the dataset's reaction SMILES ("R>>P"), whose two
    sides the convention reads against --start and --end; empty: no convention anywhere (the paper's IRC end
    checks). Comparisons are cached by structure; `counts` tallies how each was decided (a record)."""

    def __init__(self, smiles: str = ""):
        smiles = str(smiles or "")
        self.smiles = smiles
        self.side_smiles = dict(zip(SIDES, smiles.split(">>"))) if ">>" in smiles else {}
        self._st: dict = {}
        self._memo: dict = {}
        self._near_memo: dict = {}
        self.counts: Counter = Counter()

    def _near(self, S: St) -> bool:
        if S.key not in self._near_memo:
            self._near_memo[S.key] = near_cutoff(S)
        return self._near_memo[S.key]

    def st(self, node) -> St:
        k = id(node)
        hit = self._st.get(k)
        if hit is None or hit.node is not node:
            hit = St(node)
            if len(self._st) > 20000:
                self._st.clear()
            self._st[k] = hit
        return hit

    def side(self, ref, cand, *, smiles: Optional[str] = None, atom_map: str = "identity") -> dict:
        """The verdict on `cand` as the species of `ref`: {"verdict": "same" | "other" | "ambiguous", "how"}.
        `smiles`: the dataset's SMILES of ref's side (only for --start / --end); `atom_map`: "identity" (the two
        share one atom numbering) or "min_edit" (ref's numbering is its own)."""
        R, C = self.st(ref), self.st(cand)
        key = (R.key, C.key, smiles or "", atom_map)
        if key in self._memo:
            return self._memo[key]
        c = compare(C, R)                                  # as mepd.connects compares (IRC end, listed)
        if not c.graph:
            if len(R.sym) != len(C.sym) or R.sym != C.sym and atom_map == "identity":
                res = {"verdict": "other", "how": "graphs differ (no atom map)"}
            elif not (self._near(R) or self._near(C)):
                res = {"verdict": "other", "how": "bond rule: firm (no pair near the cutoff)"}
            else:
                pi = {i: i for i in range(len(R.sym))} if atom_map == "identity" else min_edit(R, C)
                if pi is None:
                    res = {"verdict": "other", "how": "graphs differ (no atom map)"}
                else:
                    rs = rule_side(R, C, pi)
                    if rs["state"] == "firm":
                        res = {"verdict": "other", "how": "bond rule: firm"}
                    elif rs["state"] == "undecided":
                        res = {"verdict": "ambiguous", "how": "bond rule: undecided"}
                    else:
                        vs = []
                        for k in READ:
                            EL, EX = readings(R, C, rs)[k]
                            ck = compare(R, C, EL, EX, one_graph=True)
                            vs.append(_after_graph(ck, R, C, smiles, EL, EX))
                        v = vs[0][0] if vs[0][0] == vs[1][0] else "ambiguous"
                        res = {"verdict": v, "how": f"bond rule: artifact, readings {vs[0][1]} / {vs[1][1]}"}
        else:
            v, how = _after_graph(c, R, C, smiles)
            res = {"verdict": v, "how": how}
        self.counts[f"{res['verdict']}: {res['how'].split(',')[0].split(' (')[0]}"] += 1
        if len(self._memo) > 200000:
            self._memo.clear()
        self._memo[key] = res
        return res

    def same(self, ref, cand, *, smiles: Optional[str] = None, atom_map: str = "identity") -> bool:
        """`cand` is `ref`'s species by the paper's test ("ambiguous" is not)."""
        return self.side(ref, cand, smiles=smiles, atom_map=atom_map)["verdict"] == "same"

    def same_atoms_bonded(self, a, b) -> bool:
        """mepd.compare.same_atoms_bonded read with the bond rule: the same pairs bonded, or the pairs bonded in one
        of the two only are all artifacts (one contact read two ways). Two structures that cannot be compared atom
        by atom are not known to differ (True), as the callers' own wrappers read it."""
        A, B = self.st(a), self.st(b)
        if A.sym != B.sym or a.graph is None or b.graph is None:
            return True
        if A.E == B.E:
            return True
        return rule_side(A, B, {i: i for i in range(len(A.sym))})["state"] == "artifact"

    def identity(self, a, b) -> bool:
        """An identity reaction (team47 A1) by the paper's test: one species, other atoms bonded."""
        return self.same(a, b) and not self.same_atoms_bonded(a, b)

    def summary(self) -> dict:
        return {"test": "paper", "smiles": bool(self.side_smiles), "comparisons": dict(sorted(self.counts.items()))}


def test_name(inputs) -> str:
    """The profile's species test: "paper" or "mepd" (the default)."""
    pmi = getattr(inputs, "path_min_inputs", None)
    value = str(getattr(pmi, "species_test", "mepd") or "mepd").lower()
    if value not in ("mepd", "paper"):
        from mepd.errors import InputsError

        raise InputsError(f'[path_min_inputs] species_test must be "mepd" or "paper", not {value!r}.')
    return value


_ACTIVE: dict = {}


def from_inputs(inputs) -> Optional[PaperTest]:
    """The PaperTest of a profile with species_test = "paper" (one per profile object and SMILES, so the splitter's
    pairs and the classification share its cache), else None."""
    if test_name(inputs) != "paper":
        return None
    smiles = str(getattr(inputs.path_min_inputs, "species_smiles", "") or "")
    key = (id(inputs), smiles)
    test = _ACTIVE.get(key)
    if test is None:
        _ACTIVE.clear()
        test = _ACTIVE[key] = PaperTest(smiles)
    return test
