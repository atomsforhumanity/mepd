"""The methods mepd's features are built on, and where to cite them: served
to the web UI's References tab, so the rest of the UI can explain features
without inline citations.

Network expansion's entries come from `mepd.discovery.network_expansion.
REFERENCES` (also written into its summary.json); the rest mirror the
citations in the docstrings of the code that implements them.
"""

from __future__ import annotations

import re

_DOI = re.compile(r"doi:\s*(10\.\S+?)[.,;)]*$")
_URL = re.compile(r"https?://[^\s)]+?(?=[.,;]?(?:\)|\s|$))")

_OTHER = [
    {
        "feature": "Fragment orbitals",
        "where": "Orbitals › Fragments (in any 3D view with orbitals, and Design)",
        "items": [
            {"what": "Frontier orbitals: reactivity from one molecule's HOMO and another's LUMO",
             "cite": ["K. Fukui, T. Yonezawa, H. Shingu, J. Chem. Phys. 20, 722 (1952), doi:10.1063/1.1700523"]},
            {"what": "Interaction grows with orbital overlap and falls with the energy gap (second-order perturbation)",
             "cite": ["G. Klopman, J. Am. Chem. Soc. 90, 223 (1968), doi:10.1021/ja01004a002",
                      "L. Salem, J. Am. Chem. Soc. 90, 543 (1968), doi:10.1021/ja01005a001"]},
            {"what": "Symmetry-forbidden overlap (zero HOMO-LUMO overlap, e.g. suprafacial [2+2])",
             "cite": ["R. B. Woodward, R. Hoffmann, Angew. Chem. Int. Ed. 8, 781 (1969), doi:10.1002/anie.196907811"]},
            {"what": "The whole system's orbitals as fragment orbitals (charge decomposition analysis)",
             "cite": ["S. Dapprich, G. Frenking, J. Phys. Chem. 99, 9352 (1995), doi:10.1021/j100023a009"]},
            {"what": "Overlap integrals over Cartesian Gaussians",
             "cite": ["S. Obara, A. Saika, J. Chem. Phys. 84, 3963 (1986), doi:10.1063/1.450106"]},
        ],
    },
    {
        "feature": "Bond orbitals",
        "where": "Orbitals › Bonds (in any 3D view with orbitals, and Design)",
        "items": [
            {"what": "Intrinsic atomic orbitals (IAOs) and intrinsic bond orbitals (IBOs)",
             "cite": ["G. Knizia, J. Chem. Theory Comput. 9, 4834 (2013), doi:10.1021/ct400687b"]},
            {"what": "Electron flow along a reaction path: the few bond orbitals that change are the curly arrows",
             "cite": ["G. Knizia, J. E. M. N. Klein, Angew. Chem. Int. Ed. 54, 5518 (2015), doi:10.1002/anie.201410637"]},
            {"what": "The orbital change measure, and following orbitals from frame to frame by overlap",
             "cite": ["J. E. M. N. Klein, G. Knizia, Angew. Chem. Int. Ed. 57, 11913 (2018), doi:10.1002/anie.201805511",
                      "J. E. M. N. Klein, G. Knizia, H. S. Rzepa, ChemistryOpen 8, 1244 (2019), doi:10.1002/open.201900099"]},
            {"what": "Orbital centroids as curly arrows",
             "cite": ["G. Vidossich, A. Lledós, Dalton Trans. 43, 11145 (2014), doi:10.1039/C4DT00251B"]},
            {"what": "Localization by atomic populations (the exponent-2 functional)",
             "cite": ["J. Pipek, P. G. Mezey, J. Chem. Phys. 90, 4916 (1989), doi:10.1063/1.456588"]},
            {"what": "The MINAO reference basis (as distributed with PySCF)",
             "cite": ["Q. Sun et al., J. Chem. Phys. 153, 024109 (2020), doi:10.1063/5.0006074"]},
        ],
    },
    {
        "feature": "Drawing (ReShiki)",
        "where": "Draw (the tool in the rail)",
        "items": [
            {"what": "ReShiki, the chemical drawing editor of the Draw tool, by Ameyanagi and ReShiki contributors "
                     "(MIT OR Apache-2.0), embedded unchanged",
             "note": "ReShiki asks for no citation. Below is the acknowledgement it suggests for work whose "
                     "structures or schemes it drew.",
             "cite": ["Chemical structures and reaction schemes were drawn using ReShiki (https://reshiki.com/).",
                      "Source: https://github.com/Ameyanagi/ReShiki"]},
        ],
    },
    {
        "feature": "QM/MM",
        "where": "Put in explicit solvent (QM/MM), QM/MM systems",
        "items": [
            {"what": "Subtractive (ONIOM) QM/MM embedding",
             "cite": ["M. Svensson, S. Humbel, R. D. J. Froese, T. Matsubara, S. Sieber, K. Morokuma, J. Phys. Chem. "
                      "100, 19357 (1996), doi:10.1021/jp962071j"]},
            {"what": "Link atoms capping the QM region",
             "cite": ["U. C. Singh, P. A. Kollman, J. Comput. Chem. 7, 718 (1986), doi:10.1002/jcc.540070604"]},
            {"what": "QM/MM methods (additive scheme, boundaries, mechanical embedding)",
             "cite": ["H. M. Senn, W. Thiel, Angew. Chem. Int. Ed. 48, 1198 (2009), doi:10.1002/anie.200802019"]},
            {"what": "GFN-FF force field (the default environment)",
             "cite": ["S. Spicher, S. Grimme, Angew. Chem. Int. Ed. 59, 15665 (2020), doi:10.1002/anie.202004239"]},
            {"what": "OpenMM (AMBER environments)",
             "cite": ["P. Eastman et al., PLoS Comput. Biol. 13, e1005659 (2017), doi:10.1371/journal.pcbi.1005659"]},
            {"what": "Free-energy paths of the QM region (mean force over environment dynamics)",
             "cite": ["H. Hu, Z. Lu, W. Yang, J. Chem. Theory Comput. 3, 390 (2007), doi:10.1021/ct600240y",
                      "H. Hu, Z. Lu, J. M. Parks, S. K. Burger, W. Yang, J. Chem. Phys. 128, 034105 (2008), "
                      "doi:10.1063/1.2816557"]},
            {"what": "Partial Hessian vibrational analysis (frozen environment)",
             "cite": ["H. Li, J. H. Jensen, Theor. Chem. Acc. 107, 211 (2002), doi:10.1007/s00214-002-0356-6"]},
        ],
    },
    {
        "feature": "Reactions in a protein (QM/MM)",
        "where": "Place in a protein (QM/MM), QM/MM system at this site",
        "items": [
            {"what": "AutoDock Vina (rigid docking of the species, site search)",
             "cite": ["J. Eberhardt, D. Santos-Martins, A. F. Tillack, S. Forli, J. Chem. Inf. Model. 61, 3891 (2021), "
                      "doi:10.1021/acs.jcim.1c00203",
                      "O. Trott, A. J. Olson, J. Comput. Chem. 31, 455 (2010), doi:10.1002/jcc.21334"]},
            {"what": "PDBFixer and OpenMM (protein preparation, hydrogens, water)",
             "cite": ["P. Eastman et al., PLoS Comput. Biol. 13, e1005659 (2017), doi:10.1371/journal.pcbi.1005659"]},
            {"what": "AMBER ff14SB protein force field",
             "cite": ["J. A. Maier, C. Martinez, K. Kasavajhala, L. Wickstrom, K. E. Hauser, C. Simmerling, J. Chem. "
                      "Theory Comput. 11, 3696 (2015), doi:10.1021/acs.jctc.5b00255"]},
            {"what": "TIP3P water",
             "cite": ["W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey, M. L. Klein, J. Chem. Phys. 79, "
                      "926 (1983), doi:10.1063/1.445869"]},
            {"what": "Open Babel (PDBQT files for Vina)",
             "cite": ["N. M. O'Boyle et al., J. Cheminform. 3, 33 (2011), doi:10.1186/1758-2946-3-33"]},
        ],
    },
    {
        "feature": "Initial path",
        "where": "Settings › Initial path",
        "items": [
            {"what": "Geodesic interpolation (the default)",
             "cite": ["X. Zhu, K. C. Thompson, T. J. Martínez, J. Chem. Phys. 150, 164103 (2019), "
                      "doi:10.1063/1.5090303"]},
            {"what": "Linear synchronous transit (LST)",
             "cite": ["T. A. Halgren, W. N. Lipscomb, Chem. Phys. Lett. 49, 225 (1977), "
                      "doi:10.1016/0009-2614(77)80574-5"]},
            {"what": "Image-dependent pair potential (IDPP)",
             "cite": ["S. Smidstrup, A. Pedersen, K. Stokbro, H. Jónsson, J. Chem. Phys. 140, 214106 (2014), "
                      "doi:10.1063/1.4878664"]},
        ],
    },
    {
        "feature": "Path search",
        "where": "Settings › Advanced",
        "items": [
            {"what": "Recursive autosplitting of multi-step paths into elementary steps (MSMEP)",
             "cite": ["J. D. Estrada Pabón, M. Stöhr, D. Hait, T. J. Martínez, “A Recursive Algorithm for Finding "
                      "Multi-Step Reaction Mechanisms”, ChemRxiv (2026), doi:10.26434/chemrxiv.15006363/v1"]},
            {"what": "Energy-weighted spring constants (k, delta_k)",
             "cite": ["doi:10.1021/acs.jctc.1c00462"]},
            {"what": "MLP-GI path method (geodesic path length on the energy surface)",
             "cite": ["Efficient Discovery of Transition States on Machine-Learned Potential Energy Surfaces via "
                      "Geodesic Path Optimization, J. Chem. Theory Comput. (2025), doi:10.1021/acs.jctc.5c01221"]},
            {"what": "FIRE chain optimizer",
             "cite": ["E. Bitzek, P. Koskinen, F. Gähler, M. Moseler, P. Gumbsch, Phys. Rev. Lett. 97, 170201 "
                      "(2006), doi:10.1103/PhysRevLett.97.170201"]},
        ],
    },
    {
        "feature": "ML TS generators",
        "where": "Transition state › ML model guess; Settings › Path method › ML model + TS check",
        "items": [
            {"what": "MolGEN (flow matching from noise, conditioned on reactant and product)",
             "cite": ["P. Tuo, J. Chen, J. Li, “Flow matching for reaction pathway generation”, Nat. Commun. 17, "
                      "8769 (2026), doi:10.1038/s41467-026-75654-w"]},
            {"what": "ReCurveflow (flow along a curved reaction trajectory; TS at its midpoint)",
             "cite": ["S. Baek, M. Gim, J. Kang, “ReCurveflow: A Flow Matching Framework that Learns Curved "
                      "Reaction Trajectories to Predict Transition State Geometries”, arXiv:2608.20869 (2026)"]},
            {"what": "Drift-React (one-pass reaction path)",
             "cite": ["M. Schlama, P. Schwaller, “Drift-React: One-step Generation of Reaction Pathways via SE(3) "
                      "Drifting Fields”, arXiv:2605.22990 (2026)"]},
            {"what": "Transition1x, the training set of all three",
             "cite": ["M. Schreiner, A. Bhowmik, T. Vegge, J. Busk, O. Winther, Sci. Data 9, 779 (2022), "
                      "doi:10.1038/s41597-022-01870-w"]},
        ],
    },
    {
        "feature": "Atom mapping",
        "where": "Transition state, Reaction channels › Atom mapping",
        "items": [
            {"what": "SLAPMapper: sequential linear-assignment atom-to-atom mapping",
             "cite": ["S. Koda, “General and scalable atom-to-atom mapping via Weisfeiler-Lehman-like approximate "
                      "graph matching”, ChemRxiv (2025), doi:10.26434/chemrxiv-2025-hthwn"]},
        ],
    },
    {
        "feature": "Reaction channels",
        "where": "Reaction channels › conformers",
        "items": [
            {"what": "Conformer embedding budget from the rotatable-bond count",
             "cite": ["J.-P. Ebejer, G. M. Morris, C. M. Deane, J. Chem. Inf. Model. (2012)"]},
        ],
    },
    {
        "feature": "Conformers",
        "where": "Conformers (a structure's calculations); Reaction channels › conformer pools",
        "items": [
            {"what": "RDKit sampler: ETKDG distance-geometry embedding",
             "cite": ["S. Riniker, G. A. Landrum, J. Chem. Inf. Model. 55, 2562–2574 (2015), "
                      "doi:10.1021/acs.jcim.5b00654"]},
            {"what": "RDKit sampler: MMFF94 relaxation of each embedding",
             "cite": ["T. A. Halgren, J. Comput. Chem. 17, 490–519 (1996), "
                      "doi:10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P"]},
            {"what": "CREST sampler: iterative metadynamics conformer search",
             "cite": ["P. Pracht, F. Bohle, S. Grimme, Phys. Chem. Chem. Phys. 22, 7169–7192 (2020), "
                      "doi:10.1039/C9CP06869D"]},
        ],
    },
    {
        "feature": "Solvent effects and reaction conditions",
        "where": "Solvent effects (a TS search's follow-ups); Explore › Conditions",
        "items": [
            {"what": "Implicit solvent: ALPB (analytical linearized Poisson–Boltzmann), the default",
             "cite": ["S. Ehlert, M. Stahn, S. Spicher, S. Grimme, J. Chem. Theory Comput. 17, 4250–4261 (2021), "
                      "doi:10.1021/acs.jctc.1c00471"]},
            {"what": "Implicit solvent: GBSA (generalized Born, surface area) in xtb",
             "cite": ["S. Grimme, C. Bannwarth, P. Shushkov, J. Chem. Theory Comput. 13, 1989–2009 (2017), "
                      "doi:10.1021/acs.jctc.7b00118"]},
            {"what": "Implicit solvent: CPCM-X",
             "cite": ["M. Stahn, S. Ehlert, S. Grimme, J. Phys. Chem. A 127, 7036–7043 (2023), "
                      "doi:10.1021/acs.jpca.3c04382"]},
            {"what": "GFN2-xTB, which gives the solvation free energy added to other engines' energies",
             "note": "mepd's own composite: E(engine) + [E(GFN2-xTB, solvent) − E(GFN2-xTB, gas)]",
             "cite": ["C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 15, 1652–1671 (2019), "
                      "doi:10.1021/acs.jctc.8b01176"]},
            {"what": "Rates, half-lives and predicted outcomes (Eyring equation)",
             "note": "electronic barriers stand in for free energies of activation",
             "cite": ["H. Eyring, J. Chem. Phys. 3, 107–115 (1935), doi:10.1063/1.1749604"]},
        ],
    },
    {
        "feature": "Network properties",
        "where": "Explore › Conditions › Analyze network, Compare",
        "items": [
            {"what": "Degree of rate control (what controls a network-level quantity)",
             "note": "generalized to any quantity: yields, formation rates",
             "cite": ["C. T. Campbell, J. Catal. 204, 520–524 (2001), doi:10.1006/jcat.2001.3396",
                      "C. T. Campbell, ACS Catal. 7, 2770–2779 (2017), doi:10.1021/acscatal.7b00115"]},
            {"what": "Networks as Markov chains: relaxation times, first-passage times",
             "cite": ["D. J. Wales, Int. Rev. Phys. Chem. 25, 237–282 (2006), doi:10.1080/01442350600676921"]},
        ],
    },
    {
        "feature": "Substituent effects",
        "where": "Substituent effects (a TS search's or channels run's follow-ups)",
        "items": [
            {"what": "Hammett σp constants (the electronic scale shifts are read against)",
             "note": "defined for para-substituted benzoic acids; elsewhere a rough donor/acceptor ranking",
             "cite": ["C. Hansch, A. Leo, R. W. Taft, Chem. Rev. 91, 165–195 (1991), doi:10.1021/cr00002a004"]},
            {"what": "3D groups: RDKit ETKDG embedding and MMFF94",
             "cite": ["S. Riniker, G. A. Landrum, J. Chem. Inf. Model. 55, 2562–2574 (2015), "
                      "doi:10.1021/acs.jcim.5b00654"]},
        ],
    },
    {
        "feature": "Valley-ridge inflection",
        "where": "Valley-ridge inflection, Check the bifurcation",
        "items": [
            {"what": "Frequencies orthogonal to the path (projected Hessian along the IRC)",
             "cite": ["W. H. Miller, N. C. Handy, J. E. Adams, J. Chem. Phys. 72, 99 (1980), doi:10.1063/1.438959"]},
            {"what": "Converging to the exact VRI point",
             "cite": ["B. Schmidt, W. Quapp, Theor. Chem. Acc. 132, 1305 (2013)"]},
            {"what": "Covalent radii for bond detection",
             "cite": ["B. Cordero et al., Dalton Trans. 2832 (2008), doi:10.1039/b801115j"]},
        ],
    },
]


def _with_links(entry: dict) -> dict:
    items = []
    for item in entry["items"]:
        cites = []
        for text in item["cite"]:
            m = _DOI.search(text)
            u = None if m else _URL.search(text)      # software cited by its site
            cites.append({"text": text, "url": f"https://doi.org/{m.group(1)}" if m else u.group(0) if u else None})
        items.append({**item, "cite": cites})
    return {**entry, "items": items}


def references() -> list[dict]:
    """[{feature, where, items: [{what, note?, cite: [{text, url}]}]}]"""
    from mepd.discovery.network_expansion import REFERENCES as EXPANSION

    from mepd.discovery.generators import GENERATORS

    expansion = {
        "feature": "Reaction network expansion",
        "where": "Reaction network expansion",
        "items": [{"what": stage.replace("_", " ").capitalize(), "note": m["method"], "cite": m["cite"]}
                  for stage, m in EXPANSION.items()]
        # Product generators beyond the bond rules (e.g. CREST msreact).
        + [{"what": gen.label, "note": ref["method"], "cite": ref["cite"]}
           for gen in GENERATORS.values() for ref in gen.references.values()],
    }
    from mepd.discovery.nanoreactor import REFERENCES as NANOREACTOR

    nanoreactor = {
        "feature": "Nanoreactor",
        "where": "Reaction network expansion › Nanoreactor",
        "items": [{"what": stage.replace("_", " ").capitalize(), "note": m["method"], "cite": m["cite"]}
                  for stage, m in NANOREACTOR.items()],
    }
    kinetics = {
        "feature": "Kinetics",
        "where": "Analyze › Kinetics",
        "items": [
            {"what": "Degree of rate control (which barriers control what forms)",
             "cite": ["C. T. Campbell, J. Catal. 204, 520–524 (2001), doi:10.1006/jcat.2001.3396",
                      "C. T. Campbell, ACS Catal. 7, 2770–2779 (2017), doi:10.1021/acscatal.7b00115"]},
            {"what": "Thermodynamic degree of rate control (which species trap material)",
             "cite": ["C. Stegelmann, A. Andreasen, C. T. Campbell, J. Am. Chem. Soc. 131, 8077–8082 (2009), "
                      "doi:10.1021/ja9000097"]},
            {"what": "Free energies: quasi-RRHO thermal corrections",
             "cite": ["S. Grimme, Chem. Eur. J. 18, 9955 (2012), doi:10.1002/chem.201200497"]},
            {"what": "Free energies: single-point Hessians at non-stationary geometries (xtb --bhess)",
             "cite": ["S. Spicher, S. Grimme, J. Chem. Theory Comput. 17, 1701 (2021), doi:10.1021/acs.jctc.0c01306"]},
        ],
    }
    complexes = {
        "feature": "Complexes",
        "where": "Explore › select species › Combine into a complex",
        "items": [
            {"what": "Dock: automated interaction site screening (aISS) in xtb",
             "cite": ["C. Plett, S. Grimme, Angew. Chem. Int. Ed. 62, e202214477 (2023), doi:10.1002/anie.202214477"]},
            {"what": "Ensemble: CREST conformer search in NCI mode",
             "cite": ["P. Pracht, F. Bohle, S. Grimme, Phys. Chem. Chem. Phys. 22, 7169–7192 (2020), "
                      "doi:10.1039/C9CP06869D"]},
            {"what": "Solvation shell: quantum cluster growth (QCG) in CREST",
             "cite": ["S. Spicher, C. Plett, P. Pracht, A. Hansen, S. Grimme, J. Chem. Theory Comput. 18, 3174–3189 "
                      "(2022), doi:10.1021/acs.jctc.2c00239"]},
            {"what": "Packed: Packmol (when installed; else the nanoreactor's own random packing)",
             "cite": ["L. Martínez, R. Andrade, E. G. Birgin, J. M. Martínez, J. Comput. Chem. 30, 2157–2164 (2009), "
                      "doi:10.1002/jcc.21224"]},
        ],
    }
    from mepd.retro import REFERENCES as RETRO

    retro = {
        "feature": "Retrosynthesis",
        "where": "Reaction network expansion › Retrosynthesis",
        "items": [{"what": stage.replace("_", " ").capitalize().replace("Local-llm", "Local LLM")
                   .replace("Reactiont5", "ReactionT5").replace("Aizynthfinder", "AiZynthFinder"),
                   "note": m["method"], "cite": m["cite"]} for stage, m in RETRO.items()],
    }
    return [_with_links(e) for e in [*_OTHER, expansion, nanoreactor, retro, kinetics, complexes]]


# ------------------------------------------------------------ further reading
# "Further reading" (FurtherReading.js): per topic, the work that led to that page. Edit here only.
# Topics: "home", the tools ("channels", "nanoreactor", "networks"), and the workbench's pages
# ("graph", "reaction", "analyze:<view>", "job:<op>" for a calculation's page by its operation).
#   refs:   the References section "All references for ..." opens, or None
#   dois:   citations taken from references() by DOI (never new ones; the test checks)
#   stacks: True shows STACKS_CHANNELS
# Each DOI's link reads LABELS[doi][0]; its title (Crossref, checked 2026-12-03) is shown under it.

# Our Stacks pubs on the TS channels search. Not released yet: fill in each "url" (and the
# collection's) once Jan has uploaded them; until one is set they show as "(links coming)".
# Pub 1 (the Method) first. Titles change with the final rerun: update them here.
STACKS_CHANNELS = {
    "label": "Stacks pubs on the TS channels search",
    "url": None,
    "pubs": [
        {"title": "Searching for the lowest transition state from several conformer pairs and atom mappings", "url": None},
        {"title": "Of 20 Claisen conformer pairs searched alone, 10 reach the chair TS and 8 a higher TS", "url": None},
        {"title": "At g-xTB, 54.3% of 111,163 Reaction-QM reactions have a route below the listed TS", "url": None},
        {"title": "Most routes below Reaction-QM's TSs pass through an intermediate, two thirds by highest TS",
         "url": None},
        {"title": "The dataset's pair finds a lower route for 46 of 161 Reaction-QM reactions, five pairs 121",
         "url": None},
        {"title": "The TS channels search misses a lower route in about 1 in 7 valid Reaction-QM reactions", "url": None},
        {"title": "In 6.0% of Reaction-QM reactions, the TS's IRC misses a listed reactant or product", "url": None},
        {"title": "At DFT, 20 of 50 g-xTB routes below Reaction-QM TSs stay lower, and in 24 a TS fails", "url": None},
    ],
}

LABELS = {
    "10.26434/chemrxiv.15006363/v1": ("Estrada Pabón et al., ChemRxiv 2026",
                                      "A Recursive Algorithm for Finding Multi-Step Reaction Mechanisms"),
    "10.1038/nchem.2099": ("Wang et al., Nat. Chem. 2014", "Discovering chemistry with an ab initio nanoreactor"),
    "10.1002/jcc.23271": ("Zimmerman, J. Comput. Chem. 2013",
                          "Automated discovery of chemically reasonable elementary reaction steps"),
    "10.1038/s43588-021-00101-3": ("Zhao and Savoie, Nat. Comput. Sci. 2021",
                                   "Simultaneously improving reaction coverage and computational cost in automated "
                                   "reaction prediction tasks"),
    "10.1006/jcat.2001.3396": ("Campbell, J. Catal. 2001", "Finding the Rate-Determining Step in a Mechanism"),
    "10.1021/ja9000097": ("Stegelmann et al., J. Am. Chem. Soc. 2009",
                          "Degree of Rate Control: How Much the Energies of Intermediates and Transition States "
                          "Control Rates"),
    "10.1063/1.438959": ("Miller et al., J. Chem. Phys. 1980", "Reaction path Hamiltonian for polyatomic molecules"),
    "10.1021/acs.jcim.5b00654": ("Riniker and Landrum, J. Chem. Inf. Model. 2015",
                                 "Better Informed Distance Geometry: Using What We Know To Improve Conformation "
                                 "Generation"),
    "10.1039/C9CP06869D": ("Pracht et al., Phys. Chem. Chem. Phys. 2020",
                           "Automated exploration of the low-energy chemical space with fast quantum chemical methods"),
    "10.1002/anie.202214477": ("Plett and Grimme, Angew. Chem. 2023",
                               "Automated and Efficient Generation of General Molecular Aggregate Structures"),
    "10.1021/acs.jctc.1c00471": ("Ehlert et al., J. Chem. Theory Comput. 2021",
                                 "Robust and Efficient Implicit Solvation Model for Fast Semiempirical Methods"),
    "10.1021/cr00002a004": ("Hansch et al., Chem. Rev. 1991",
                            "A survey of Hammett substituent constants and resonance and field parameters"),
    "10.1021/jp962071j": ("Svensson et al., J. Phys. Chem. 1996",
                          "ONIOM: A Multilayered Integrated MO + MM Method for Geometry Optimizations and Single "
                          "Point Energy Predictions"),
    "10.1002/anie.200802019": ("Senn and Thiel, Angew. Chem. 2009", "QM/MM Methods for Biomolecular Systems"),
    "10.1038/s41467-026-75654-w": ("Tuo et al., Nat. Commun. 2026", "Flow matching for reaction pathway generation"),
    "10.1021/acs.jcim.1c00203": ("Eberhardt et al., J. Chem. Inf. Model. 2021",
                                 "AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings"),
}

_MSMEP = "10.26434/chemrxiv.15006363/v1"
_NANOREACTOR = {"refs": "Nanoreactor", "dois": ["10.1038/nchem.2099"]}
_CHANNELS = {"refs": "Reaction channels", "stacks": True}
_EXPANSION = {"refs": "Reaction network expansion", "dois": ["10.1002/jcc.23271", "10.1038/s43588-021-00101-3"]}
_PATHS = {"refs": "Path search", "dois": [_MSMEP]}
_QMMM = {"refs": "QM/MM", "dois": ["10.1021/jp962071j", "10.1002/anie.200802019"]}
_PROTEIN = {"refs": "Reactions in a protein (QM/MM)", "dois": ["10.1021/acs.jcim.1c00203"]}
_VRI = {"refs": "Valley-ridge inflection", "dois": ["10.1063/1.438959"]}

FURTHER_READING = {
    # Home: what its tools start (Reaction channels, Nanoreactor, Reaction networks).
    "home": {"refs": None, "stacks": True, "dois": ["10.1038/nchem.2099", "10.1002/jcc.23271"]},
    "channels": _CHANNELS,
    "nanoreactor": _NANOREACTOR,
    "networks": _EXPANSION,
    # The workbench.
    "graph": _PATHS,
    "reaction": _PATHS,
    "analyze:reactions": _PATHS,
    "analyze:kinetics": {"refs": "Kinetics", "dois": ["10.1006/jcat.2001.3396", "10.1021/ja9000097"]},
    # A calculation's page: the References section its "?" (explain.json) points at, and the
    # citations of that section's main method(s). (A tool's own runs show the tool's topic.)
    "job:channels-more": _CHANNELS,
    "job:nanoreactor-more": _NANOREACTOR,
    "job:ts": _PATHS,
    # Single-ended GSM driven by bond changes (Zimmerman's SE-GSM), on mepd's path search
    "job:segsm": {"refs": "Path search", "dois": ["10.1002/jcc.23271", _MSMEP]},
    "job:generate-ts": {"refs": "ML TS generators", "dois": ["10.1038/s41467-026-75654-w"]},
    "job:network-splits": _PATHS,
    "job:conformers": {"refs": "Conformers", "dois": ["10.1021/acs.jcim.5b00654", "10.1039/C9CP06869D"]},
    "job:complex": {"refs": "Complexes", "dois": ["10.1002/anie.202214477"]},
    "job:solvent": {"refs": "Solvent effects and reaction conditions", "dois": ["10.1021/acs.jctc.1c00471"]},
    "job:substituents": {"refs": "Substituent effects", "dois": ["10.1021/cr00002a004"]},
    "job:vri": _VRI,
    "job:vri-check": _VRI,
    "job:vri-surface": _VRI,
    "job:qmmm-build": _QMMM,
    "job:qmmm-inspect": _QMMM,
    "job:qmmm-reaction": _QMMM,
    "job:qmmm-embed": _QMMM,
    "job:qmmm-protein-sites": _PROTEIN,
    "job:qmmm-protein-build": _PROTEIN,
}

# Pages with no published work in references() to point at (yet): no button is shown.
FURTHER_READING_NONE_YET = {
    "react": "the three steps in one window: each step runs a tool that has its own reading (Nanoreactor, Single-ended GSM)",
    "draw": "mepd's own editor (Design), and ReShiki's behind a button: its credit and links show with it and under References › Drawing (ReShiki)",
    "jobs": "the list of calculations",
    "design": "molecule builder (RDKit); its orbital panels have their own References sections",
    "analyze:landscape": "mepd's own drawing of the kinetics run",
    "job:retrosynthesis": "its search (Retro*) is cited by arXiv id only, with no link",
    "job:reaction-retry": "its \"?\" points at a References section (Solvation) that does not exist",
    **{f"job:{op}": "no References section for this operation" for op in [
        "tsopt", "design-tsopt", "optimize", "design-optimize", "hessian-sample", "hessian-global",
        "mechanochem", "variant-fast", "variant-reopt", "orbitals", "addmol-test"]},
}


def further_reading() -> dict:
    """{topics: {topic: {refs, links: [{label, title, url} | {label, url, pubs}]}}, none_yet: {topic: why}}"""
    by_doi = {}
    for group in references():
        for item in group["items"]:
            for c in item["cite"]:
                if c["url"]:
                    by_doi.setdefault(c["url"].removeprefix("https://doi.org/").lower(), c)
    topics = {}
    for topic, entry in FURTHER_READING.items():
        links = [STACKS_CHANNELS] if entry.get("stacks") else []
        for doi in entry.get("dois", []):
            label, title = LABELS[doi]
            links.append({"label": label, "title": title, "text": by_doi[doi.lower()]["text"],
                          "url": by_doi[doi.lower()]["url"]})
        topics[topic] = {"refs": entry.get("refs"), "links": links}
    return {"topics": topics, "none_yet": FURTHER_READING_NONE_YET}
