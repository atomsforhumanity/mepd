# Changelog

All notable changes to mepd are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Add each change under `Unreleased` as you make it, in the group it belongs to
(Added, Changed, Deprecated, Removed, Fixed, Security). On a release, rename
`Unreleased` to the version and date, and start a new empty `Unreleased`.

A change that alters the numbers a method produces (energies, paths, which TS or minimum is found, a
frequency check) also bumps that method's epoch in `mepd/numerics.py` and says so in a **Numerics:** note.

## [Unreleased]

### Added
- **Numerics epochs per method (`mepd.numerics`).** What a result was computed with, so a stored path search, TS or explorer-ledger answer is reused only under the same numbers (Jan's decision 3). Each method (energies, frequencies, interpolation, minimize, TS search, IRC, NEB, FNEB, GSM, FSM-TS, MSMEP) has an epoch, bumped by any commit that changes its numbers; a method's epoch covers the methods it uses (FSM-TS: FNEB, TS search, minimization, frequencies and its GSM and NEB fallbacks). `numerics_epoch(*methods)` gives the string: the epochs, the axtb and qcopt versions the methods call, the GSM binary's hash when GSM is used, and `+<commit>.dirty.<diff>` for uncommitted edits. A committed checkout is named by its epochs alone, so results stay reusable across commits that change only speed or docs. Starts at energies 2 (ce07475), frequencies 2 (44480c3) and NEB 2 (9eda03d); everything else 1. MLP-GI (`mlpgi`) depends on energies, interpolation and minimization and adds ASE's version (its FIRE drives the path); with `mlp_model=` (and `mlp_checkpoint=`) the string also names the ML potential, its package's version and the checkpoint file's hash. `tests/test_numerics.py`.
- **Manual: a settings reference for every calculation** (`/manual/settings`). Each calculation the web app offers, with every setting its form shows (the default it starts from, what it does, when it applies, its CLI flag) and the options of the mepd command behind it that the form leaves at mepd's defaults, e.g. the Nanoreactor's MD time step (0.5 fs), Fermi smearing (3000 K) and wall force (20 kcal/mol/Å); plus the interactive Reactor's MD settings (thermostat, time step, smearing, wall, piston, pull). It is written from the operations registry and the CLI, so it lists every feature of the running version and can't fall behind; before, defaults such as the MD's could only be read in the code. Every calculation form links to its section ("All settings and defaults"), the Reactor card to its own. `mepd/web/settings_ref.py`; `tests/test_manual.py` checks every operation and setting has its anchor.
- **Web: *Add a molecule*, a page that answers "would one more molecule in the flask give me more of this product?" on a finished network.** A new canvas tab beside Kinetics and Landscape (`#/add-molecule`; also Explore › select a species › *Make more of it*), over `mepd addmol` and its files (manual page *Add a molecule*; `docs/web.md`).
  - **Target and conditions, then what limits it today, before any candidate:** the degree-of-rate-control order (steps to lower, competing steps not to lower, traps), or, where the network makes none of the target, the easiest route with each step's height against the barrier the conditions allow.
  - **Candidates, several at once:** SMILES lines with a name and an amount, a candidates file (JSON, as a generative model writes it), an `.xyz` file, or the molecule in Design; *Download the query file* for a model. One calculation tests them all (`mepd addmol test`, the hidden operation `addmol-test`; not available in the public demo).
  - **Results arrive without a reload, cheapest layer first:** one line per candidate, ranked by the gain of the target (target, how soon, whether the molecule is returned and where it rests, the largest step change with its spread), every number tagged `est.` or `verified`; a change no larger than its spread is flagged. The detail shows each step's barrier without and with the molecule in two groups (through the molecule; only because amounts moved), what is new, the layers and every calculation that gave no number with its reason, and the TS in 3D. Ticked candidates are compared step by step. A molecule that does nothing, a failed layer and kinetics that cannot be built each say so.
  - **A test as it streams:** the detail leads with the answer (route peak without and with the molecule, the target's amount with its spread interval, the molecule's fate, the steps not scanned and why; *Not a verdict yet* while a stage runs, a step rests on an estimate or was not scanned), shows the three stages (quick estimate, verification, scan) with their progress and first-number times, keeps the step table still while rows arrive and are replaced (an estimate drawn hollow and dashed; verified rows *beside* or *takes part*), lists every scan, and opens a verified TS from its own file or says the file is gone. *Scans* in the form sets how many scans a test runs.
  - **Replay and the route's peak over time:** a finished test is played again by its rows' arrival times (a small bar, or a click in the curve): the page as it stood then, from the rows in by then and the kinetics run again on them. The highest point of the easiest route with the molecule is drawn as a step curve against the same without it and what the conditions allow. Stages that run at the same time are shown as such; scans are one per reaction, in lanes; the estimate's uncertainty is read from the result file; steps whose verification led to other species show where each pose led; a remote run's TS files are read from `files.tgz` beside its result.
  - **When to stop waiting:** the answer says *Settled after* a time once no reaction is left that could lower the target's route (the curve marks it), and that rows still to come may move the peak; a molecule that changes nothing reads as a settled no-effect only then. Side reactions are a folded list under the answer, scanned only on request (*also scan side reactions*); *Scans* is an upper bound, 25 by default. One test takes at most 4 CPUs (`mepd addmol test --cores`), and the page is not offered in the public demo. Takes-part rows that all lie above the same reaction with the molecule beside are said to be no route; steps that use a species whose free energy is fixed only together with others are marked *shared G*. On a phone the map opens on the overview when a candidate is shown.
  - **On the network map:** *Show on the map* keeps a candidate as an `added_molecule` variant (Explore's Network picker lists it); steps that go through the molecule are coloured by the change of their barrier, dashed while an estimate, molecules it binds get a doubled border, and the rest of the map is faded. Kinetics' *Network* menu does not list these variants, and *Update* is not offered for them.
  - `mepd/web/addpage.py`, endpoints under `/api/addmol`, `static/js/components/AddMolecule.js`, `AddMoleculeMarks.js`, `static/addmol.css`; `tests/test_addpage_web.py`; `benchmarks/diagnostics/addmol/synthetic_results.py` (invented result files for the page's states).
- **`mepd addmol`: add a molecule to a finished network and read what it does to a target (headless; a versioned query and result format).** For "would this molecule catalyse the step I care about", without the web UI and in files a program or a generative model can read and write. Manual: `docs/add-molecule.md`.
  - The parent is either a finished `mepd discovery expand` run, read as the explorer's own molecule-level network (`mepd.discovery.parent`: `mepd.discovery.molecules.build` on the run's energies, every IRC-verified step in it whether the run's kinetics had it open or closed, missing thermal corrections computed with the run's own code), or a workspace's kinetic model. A step given with a candidate as a TS geometry and its two ends is put on the parent's scale as a whole (`mepd.discovery.parent.ts_step`, `on_parent_scale`): above the parent's own free energies of its molecules and the added molecule's lowest form; `--steer` puts it on the parent's steering level by single points, and the read-out says when the steps compared are not at one level (`mixed_levels`). A mirror-image twin step carries its original's frames reflected.
  - `mepd addmol adopt RUN WORKSPACE`: a finished `mepd discovery expand` run into a workspace without a server, through the web's own adoption of a running expansion (`mepd.web.added.adopt_run`), and the energies of its mixtures' molecules. What the workspace's kinetics do not carry over from the explorer's is listed in the manual page.
  - `mepd addmol query RUN_OR_WORKSPACE --target ... --initial SPECIES=M ... -o query.json`: the query file (`mepd-addmol-query`, version 1; plain JSON, kcal/mol, Å, mol/L): conditions, every species with SMILES, coordinates and amounts over time, every step with its ends and TS in one atom order, the bonds that change as atom-index pairs, barriers, and what limits the target: the degree of rate control of every TS with the order of work it gives, or, where the network makes none of the target (a degree of control is then not defined, and the file says so), its lowest-peak routes and each step's height above the access cutoff.
  - `mepd addmol test query.json -c SMILES --amount M -o results/` (or `--candidates file.json`: many candidates, as SMILES or coordinates, each optionally with a proposed pose beside a named step and with estimates from elsewhere): one result file per candidate (`mepd-addmol-result`, version 1), rewritten as numbers come: the target's amount and time without and with the molecule, each parent step's apparent barrier before and after, the routes that carry the target's material, new species, the molecule's resting state and fate (regenerated, consumed, bound and inert, no part; by stated rules), every number tagged with its layer, level and `est` / `verified`, and what failed.
  - The kinetics (`mepd/addmol.py`, on the workspace's `mepd.microkinetics`): complexes X.C are species (X + C ⇌ X.C, then X.C → Y.C through the TS with C beside it), so saturation, the resting state and product inhibition come from the kinetics; a step in which C takes part and is returned has C on both sides; the TS is counted from the separated molecules, so C's binding to the reactant end is not counted twice. `first_order` gives d ln Q = Σ X_i (−ΔΔG_i/RT) beside the full kinetics.
  - Three stages per candidate, each streamed into the result file in the order of what limits the target. (1) The quick bystander estimate of every step (`mepd.bystander`, 1 repeat; rows marked `est`; `--estimate-spread` for the placer's default setting). (2) The verification of each step with the molecule beside it (`mepd variant --mode reoptimize`'s function on the estimate's complexes, two poses: the lower TS, their difference as the row's spread): a verified row replaces the estimate; one whose IRC shows the molecule taking part is a verified step with the molecule; one that joins other species is reported as leading elsewhere. (3) The relay scan (`--scan N` reactions): `mepd channels` between the two ends of a net reaction of the parent (molecules the same on both sides dropped) with the molecule beside them and mechanisms through the molecule explored (`--explore-mechanisms 8 --explore-molecule`, `--search-budget 300`); the next reaction is the one whose barrier, if it were gone, would lower the route peak to the target most, derived again each time a lane frees; three scans side by side on 32 threads, each held to its own cores; every verified TS that joins the two ends is put on the parent's scale as it is found and the kinetics recomputed each time a step's lowest TS changes; `scan` says which steps were scanned, which were left and why, `summary` how every step ended. Estimates add no bound species to the kinetics; only a verified binding does.
  - The three kinds of work run side by side in one order, reaction by reaction, derived at the start from the parent's network alone: three scan lanes on a quarter of the cores each and the estimates and verification on the last quarter (a verification that is ready goes before the next estimate); when the scans end, every core goes to the estimates and verification (`scan.cores`). A reaction is scanned if, with no barrier above its ends, it would lower the target's route peak (`mepd.addmol.reach_peaks`). When none is left the target's route is settled: the file says so at its top level (`target_route_settled`) and the scans end (`scan.ended`); `--scan N` is an upper bound. Reactions that could divert material if the molecule opened them (tested once in the kinetics with the barrier removed: a change of more than 1 % of the limiting starting material in some species' final amount) are listed with that change under `scan.side_reactions` and scanned only with `--scan-side-reactions`; every reaction not scanned is in `scan.left` with its reason. Whether the molecule takes part in a TS is read from the molecule's own bonds at the TS's IRC ends (the bonds its free energy is counted with), and a candidate that is also a species of the parent is named as the added molecule by its atoms; a reaction whose two sides do not hold the same atoms is not scanned; a scan whose path searches all failed at their first step is `status: "failed"`, not "none found"; a scan stopped by a time limit is `status: "cut"`.
  - `mepd.web.added.put` records the molecule, its amount and the estimates as a variant of kind `added_molecule` beside the substituent variants (it replaces nothing of the parent); `mepd.web.added.variant_network` gives its network.
  - `mepd/addmol.py`, `mepd/cli_addmol.py`, `mepd/discovery/parent.py`, `mepd/web/added.py`; `tests/test_addmol_parent.py`, `tests/test_addmol.py` (small networks with known answers: a catalyst that saturates, a product that inhibits, a relay, a consumed reagent, a covalent cycle, an inert binder), `tests/test_addmol_web.py`.
- **Channels: a molecule added on both sides (a catalyst) is searched first where it matters, reported as it is found, and can be asked for by name.** For `mepd channels --reaction "A.C>>B.C" --explore-mechanisms N`:
  - **Order.** Path searches are queued in the order the mechanisms are ranked: SLAPMapper's own, then the explored ones by fewest bond changes, a proton passed between heteroatoms (an O–H or N–H of C) before an H handed on through a C–H. They were queued by the alphabetical order of the mechanisms' names, which put ring C–H relays before the CO₂H relay. Every mechanism is still searched; a `--search-budget` now cuts the lowest-ranked ones.
  - **`searches.json`**, rewritten whenever a search or a transition state's IRC finishes: every search with its status and the mechanism it was started for; per transition state its files, its electronic energy above the lowest start conformer, whether its IRC joins the start and the end, the bonds that differ between the IRC ends, the molecules of the start those bonds touch (atom indices, SMILES, and whether each is returned) and whether that is the mechanism searched for; at the end, the channel folder it went to. A stopped run leaves it. `start_molecules` lists the start's molecules with their atoms.
  - **`--explore-molecule SMILES`**: of the explored mechanisms, the N best-ranked in which that molecule of the start takes part (a bond that breaks or forms has one of its atoms); SLAPMapper's own mechanisms, in which it may be a bystander, are always kept.
  - **Lanes.** Searches and the TS/IRC follow-ups of finished searches share the `--workers` lanes, a follow-up taking a freed lane before the next queued search; they ran beside the searches, up to `--workers` more processes (8 searches and 8 follow-ups on 8 cores). `--workers` and `--parallel-workers` still do not bound a run by themselves (the engine's width and the last pass are sized from the CPUs the run may use): hold a run to k cores with `taskset -c` or a container limit.
  - Manual: `docs/channels_candidates.md` (sections 6 and 8–9). `mepd/atom_mapping.py` (`molecules_taking_part`, `atoms_of_molecule`), `mepd/channel_search.py` (`_SearchTable`); `tests/test_channels_search_order.py`, `tests/test_channels_searches_json.py`.
- **The bystander estimate: what a molecule beside a step does to its barrier, without a path search (`mepd.bystander`).** `bystander(frames, molecule, engine)` takes one step of a finished network (its TS and the TS's two IRC ends, one atom order) and a molecule C (conformers), places C next to each frame, relaxes C with the step's atoms held, and returns the lowest complex of each frame, C's binding to each (electronic, and a free energy at 1 mol/L), the barrier, reverse-barrier and reaction-energy shifts, and how far each moves between independent repeats (`spread`). `bystander_steps` runs it over many steps in parallel processes, in the order given; `molecule_from_smiles` makes C's conformers. Library only: no CLI or web page calls it yet.
  - **Placers, all generic** (none knows a reaction class, a functional group or a mechanism): `seeded` (C's most oppositely charged atoms against the step's atoms whose GFN2-xTB charge changes most between the ends and the TS, and against its most polar atoms), `screen-sp` and `screen-ff` (200 rigid poses, the best by single points or by point charges + a 12-6 term), `random` (`complexes.packed`), and the default `mixed` (half seeded, half `screen-sp`). After the first relaxation the three lowest poses of each frame are relaxed on the other two frames, the two lowest of each frame relaxed five times tighter, and the best carried once more: most of the lowest complexes come from these stages.
  - **Status**: `reacted` (C's or the step's own bonds changed in every pose of a frame, or in one below the lowest complex), `unmoved` (no pose of a frame moved on relaxing: a failure, not `ok`), `failed` (nothing relaxed, or no pose stayed in contact). Atom pairs of the step and C within bonding range are listed (`cross_bonds`), not judged: a coordinated Lewis acid and a new bond look alike.
  - **Free energy of binding** without relaxing the complex: translation and rotation of C and of the step replaced by the complex's and by C's six rigid-body vibrations against the held step (quasi-RRHO). 1.0 kcal/mol below a full quasi-RRHO of the relaxed complex on average over 39 frames (mean absolute 1.1, largest 4.0).
  - **Measured** (g-xTB through axtb, gas phase unless said, one thread per search; L-proline on 8 steps of an acetone + acetaldehyde network, water on 2 HCOOH steps, AlCl3 on 3 isoprene + methyl acrylate steps, the last for numerical convergence only). Random packed poses do not converge for proline (standard deviation of the barrier shift over 5 repeats 2.0-2.8 kcal/mol at 6 to 24 poses, with or without carrying); seeded poses with carrying give 0.75 (median over steps; 3.9 on the worst) but are reproducibly 5 kcal/mol off for water on HCOOH -> H2O + CO, which the single-point screen gets to 0.2; on the four hardest proline steps the mixed placer gave 0.2-1.4 where seeded gave 0.7-4.8. Over all 178 steps of the network the range over three repeats has a median of 1.7 kcal/mol, and two independent runs differ by 1.5 (rms). Against the same step verified with C present (`mepd variant --mode reoptimize`'s function), the estimate had the right sign on 9 of 10 steps and was within 2 kcal/mol on 6 (largest difference 4.2); on 3 of 13 the verification left the estimate's ends (C took part, or another saddle). The verification took 12-18 s per step at 34 atoms, the estimate 4-5 min (three repeats): the estimate orders the work, the verification gives the number. Gas-phase search + DMSO single points against DMSO throughout: barrier shifts within 0.2 kcal/mol on 4 of 6 steps, 1.2 and 2.0 off on 2, at a fifth to a ninth of the time; gas-phase binding is 3-5 kcal/mol stronger than in DMSO. Whole network (178 steps, 34 atoms) on 32 threads of a Threadripper PRO 9985WX: 31 min with the defaults (first result after 3.6 min), 4.6 min with one repeat and no polishing (first result after 54 s).
  - Manual: `docs/bystander.md`. `mepd/bystander.py`; `tests/test_bystander.py`; `benchmarks/diagnostics/addmol/place_*.py`.
- **Explorer: `--procedure staged` (off by default): the access cutoff on the explorer's own free energies, and steering single points only where they decide.** A new option of `mepd discovery expand` (`procedure="staged"` in `expand_network`; needs `--steer access --schedule async --connect-mode fast --kinetics-energy free`). `classic`, the default, is the explorer as it was: no classic code path reads anything of the staged one, and `benchmarks/known/identical.py` gives the same summaries as before.
  - **The gates on free energy, where a thermal correction exists.** The access cutoff is a free-energy barrier, and the classic procedure compares it with g-xTB electronic energies: too strict for eliminations at 1500 K (acetic acid's decarboxylation TS lies 84.25 kcal/mol above the seed against a cutoff of 83.13, and is closed), too lenient for bimolecular additions at 350-420 K. Staged compares it with electronic energy + the kinetics' thermal correction, above the seed's, wherever the structure has or gets a thermal correction: reach and open steps (`_staged_view`), the proposed pairs connected, channel sampling, rotamers, the queue priorities of both and the species proposed from. A structure without a thermal correction yet is not closed for that: within the cutoff + 15 kcal/mol (`PROVISIONAL_MARGIN_KCAL`) on its electronic energy its Hessian is computed when the reach test needs it; above, it is closed provisionally and recorded (`steps[*].closed.provisional`, `reactions[*].not_searched.provisional`, `steering.provisional_closures`). A proposed product within that margin gets its Hessian as a job of the queue before its pair is searched (a tight minimization and the thermal correction, at the pair's rank; kept over a `--resume`): a product whose free energy is over the cutoff is neither searched nor channel-sampled, and its reaction says so (`not_searched`). Not free-energy comparisons, all on the electronic height against the cutoff + 15: path-search images (the CLI raises the path searches' pruning cutoff by that much), the reactor's products (its cutoff is the cutoff + 15 minus the species' electronic height), and a species first found as an IRC end beside the asked pair, which is connected without a Hessian job (15 kcal/mol looser than classic; `irc.connected_provisionally`). The margin is one number at every temperature: a structure above it is closed without a Hessian even if its free energy would pass (possible for several-molecule products at high temperature); never stricter than classic. The main process reads each TS file and perceives its groups once per version of a step, and the decisions between two kinetics read the last gate's reach.
  - **Single points for the deciding window.** With `--steer-energies`, staged asks single points for the seed and for the *deciding window*: of each populated species, the IRC-verified open steps whose free barrier at the explorer's level is within RT ln 100 + 6 kcal/mol (`LEVEL_MARGIN_KCAL`) of the lowest one out of it, their TSs and both ends (`deciding_window`), read on the populated set of the same kinetics. These jobs rank before every other job of the queue, and a step's IRC check makes the live kinetics look again. Every other structure the kinetics use keeps the explorer's free energy plus a lent shift (`lent_shifts`: the median shift, relative to the seed's, of the refined TSs of the steps sharing a species with it, for a species that of the refined species it has a step to; failing those the median of all refined ones, else 0); a failed single point is lent one too. Known limits: a species whose only refined neighbour is the seed is lent 0, and a TS whose single point failed with no other refined TS stays at 0 (flagged by `end_shift_lent` / `shift_lent`); the live kinetics can hold a window's TS on a lent shift while its point is out; the final kinetics re-read the window on their own populated set only for molecule-level kinetics. Recorded: `steps[*].deciding_window`, `steps[*].shift_lent`, `steps[*].end_shift_lent`, `ts_energy_terms.steer: "lent"` / `shift_lent`, and `steering.level_margin_kcal`, `deciding_window_steps`, `single_points`, `shift_lent`.
  - **Measured** on a development version that also repeated the channel sampling of the deciding pairs in further rounds (eight benchmark systems, three runs per procedure; isoprene + methyl acrylate ten): those rounds found no in-window transition state that the rest did not, and are not landed, so the numbers describe code that differs from this by the removed rounds. The free-energy gate opens acetic acid's decarboxylation; the window cut the steering single points by 60-90 % on the five solution-phase systems with the same answers and saves none at 1500 K; methyl formate is slower under the switch and no longer converges within 1800 s; one acetic acid TS's thermal correction was not reproducible between runs.
  - Manual: *Network expansion › The staged procedure*. `mepd/discovery/network_expansion.py`, `cli_expand.py`; `tests/test_staged_procedure.py`; `benchmarks/staged/` (a local run of a small system with the switch, and what its summary and job log say).
- **Explorer: a run records why its numbers are what they are (recording only).** For the instruments that measure the explorer afterwards (recall, energetics), `summary.json` gains fields; nothing a run does changes: no extra electronic-structure call, no decision reads them, existing fields keep their names and meanings (`benchmarks/known/identical.py`, which now sets these fields aside by where they are, gives the same summary as before). Schema, with types and when a field is null: manual page *Network expansion › What a run records*.
  - `steps[*]`: `free_energy_barrier_kcal` (the barrier from each end on the kinetics' basis, not clamped; for a closed step only when the run computed every term, else null with `free_energy_barrier_missing`), `ts_energy_terms` (thermal correction, steering shift, whether the steering single point was used, failed or never asked for), `closed` (why the final kinetics leave it out: `reason`, `by` box or molecule kinetics, `energy_used`, `value_kcal`, `cutoff_kcal`; the reach test's two rules, missing thermal corrections, no IRC check, reached only through unchecked steps, and the molecule network's own: path peak, no reaction, spectator mismatch, unchecked whole-box TS, duplicate, TS above 0.5 Hartree), `irc` (its check's ends, time, the pair asked for), `placeholder_reason` (why a path peak stands in for a TS: the leaf TS's and the fast TS's errors, or the IRC that went elsewhere), `t_found`, `t_opened`, `reacting` (reacting atoms, reactant and product molecules, spectators), `ts_group` (TSs the kinetics count as one).
  - `species[*]`: `t_found`, `energy_terms`, `molecules` (each box's molecules with their keys and atoms).
  - `reactions[*]`: `t`, `batch`, `proposed_key` (the product as the generator made it), `not_searched` (a product above the cutoff: value and cutoff).
  - `steps_removed`: every TS found that is no step, with its reason (IRC failed and why, IRC ends one species, the same TS as another step, a path peak superseded, ...); also `step_removed` and `irc` lines in `network_aware.jsonl` as they happen.
  - `steering.level` (engine, level key, profile SHA-256 of the explorer's and the steering level) and `steering.steer_fallbacks` (each structure the final kinetics use on the explorer's energy because its steering single point failed, and why).
  - `summary_partial.json` carries the times and IRC records so far; every line of `live/events.jsonl` has a time `t`.

  Not recorded: the reactor trajectory each proposal came from (its products are pooled inside the generator), and a steering single point still out when a live kinetics ran (the final kinetics compute the missing ones themselves, so the summary has none). `mepd/discovery/network_expansion.py` (`_final_record`), `molecules.py` (`MoleculeNetwork.left_out`), `horizontal.py`, `kinetics.py` (`Step.rec`), `cli_expand.py`, `progress.py`; `tests/test_expansion_record.py`.
- **Web: Explore opens on a network map that stays readable at hundreds of reactions.** The old graph drew every structure (complexes as circles of their own), every edge (proposals never searched included) and a barrier label on each arrow, in a force layout. In a network grown from glycine (70 molecules, 237 reactions) that was a hairball of overlapping SMILES: H₂ takes part in 145 steps and water in 108, so most lines ran to the same two nodes, and the 10/20 kcal/mol colour bands made nearly every arrow red (most barriers there are 40–90). The map (`NetworkMap.js`):
  - draws each step as one arrow between the two molecules it is about, with the rest as tags (+ taken in, − given off, via); molecules that are only ever tags are listed under *Riding along*;
  - stands molecules in columns by the easiest way in from the start (the route whose highest barrier is lowest, 5 kcal/mol bins);
  - colours arrows on one scale over the workspace's own barriers (dark and thick is low), with a histogram of those barriers as the filter;
  - hides steps that were never searched, or searched without a TS, until you ask for them;
  - opens a clicked molecule's neighbourhood (made from on the left, turns into on the right, each partner labelled with its barrier and tags, a trail back);
  - lays out its easiest route as a strip.

  Names are common names or formulas, never SMILES. Phones open on the start's neighbourhood. *Graph* switches to the editable graph (connect, arrange, conditions, variants, kinetics sizing), and the choice is remembered. Manual page *Explore*.
- **Explorer: molecule-level kinetics, and two copies of the system on request.** `discovery expand --steer access --copies 2` starts from two copies of the given system side by side (`--exact` keeps it as given; one copy when two would exceed 50 atoms, or the system is charged or open-shell), so each molecule meets a copy of itself and of the others in the reactor MD, and what one copy makes meets the other copy's molecules in later runs (dimers, chain growth, a catalyst turning over on a second substrate). The steering and the answer now read molecule-level kinetics (`mepd.discovery.molecules`): each box step is the reaction of the molecules it changes (spectators out; a whole-box TS keeps the neighbours it touches only when an IRC checked it, else it is left out; a step whose TS search failed, kept at its path's highest image, is left out; in a neutral box every molecule is a species, a radical too (keyed by its bond graph, which its geometry can't change); what can't be counted as separate molecules -- the whole of a charged box of several molecules, a molecule whose key can't be made -- is one species of its own, a complex kept together as the box model keeps it, carrying its molecules' keys and why, counted in the run's answer and `kinetics.molecules.counts.complexes`; a complex reacts without its molecules' dilution, a limitation for ion pairs; and keys are made at charge 0, so a charge moving inside a charged complex is invisible ({A+ . B} and {A . B+} share a key: no reaction) and a charged fragment is keyed as a radical (CH3+ as CH3), limitations of charged systems; a radical's key is its exact bond graph with its E/Z and handedness read from 3D), each molecule's free energy at its lowest over the boxes holding it (a linear programme: every box at or above the sum of its molecules'; among its optima, the boxes closest to their own free energies, so the fit doesn't depend on the order of boxes or molecules), one TS per reaction found in several boxes, mass action (`mepd.microkinetics`) from each seed molecule at `--concentration` (standard-state units, default 1). What runs next follows Bensberg & Reiher's two criteria, both relative to the conversion with a 1e-6 floor (far more permissive than develop's 1 % of the seed at low conversion, so every benchmark run, `--steer auto` with a cutoff resolving to access, expands more): a molecule's own reactions once its integrated net flux (not the gross inflow, which fast equilibria inflate) reaches `--flux-threshold` x conversion, an encounter once its two molecules' peak concentrations multiplied do; a reactor run from the first box within reach holding the molecule or the pair probes it, at most `--max-expand` at once. A molecule or encounter to probe that no box within reach holds is said (the round's `not_probed`), not skipped silently. A QM/MM system or one under restraints keeps the box kinetics (`steering.kinetics`: "box (QM/MM or restraints)", said in the log): its steps are not computed on their reacting molecules alone. The run prints its answer from the molecule-level kinetics (each product's share of the converted material), and its settle rule watches the molecules' shares. `summary.json` carries `rounds[-1].kinetics.molecules` (the network, c0, final and peak amounts, net fluxes), `steering.kinetics` ("molecules") and `steering.copies`/`concentration`; the live kinetics carry the same. The web views and `summary.species[*]`'s concentrations still read the box kinetics. `--copies`, `--exact` and `--concentration` given without `--steer access` are said to be ignored, `--copies 2` falling back to one copy says why, and `--concentration` must be above 0. `benchmarks/score.py` scores a molecule-level run on its molecules' first passage (channel product molecules absorbing; amounts split over the channels' product sets; a radical matched by its bond graph, so methyl formate's CH3 + OCHO channel is found when made; a complex credits a channel only when it holds the channel's whole product set), and `bench.py` passes each system's concentration (gas: mole fraction x pressure; solution: its molarity) to code that takes it. Offline replay with this code on the 60 base-arm runs of as-t32-steered-1110 and the one-copy arms of as-t36-copies3-1110: the molecule model gives the box model's selectivity on all 8 systems (|RT ln| <= 0.002 kcal/mol where finite; acetic acid no decarboxylation in both). `--known` runs of one copy no longer map onto a two-copy seed (skipped, said). One copy stays the default for now: on the 8 benchmarks x 5 replicates (as-t36-copies3-1110, steered), one copy gives develop's answers (paired: 0 worse, 1 better, same cost), while two copies spend the whole 30-minute budget in the seed's reactor MD on the Diels-Alder and cyclobutene systems, and formic acid's answer swings when the second copy is read as taking part in a step it only watches.
- **Web: the landing's glycine network is a free-energy run.** Rerun with the explorer's free-energy fix (Astera cluster, 16 workers, 2.5 h): rates from free energies on all 1084 structures, DFT steering on every one, no gaps. Per glycine, CO₂ + methylamine 0.99 (the electronic run had methylcarbamic acid 0.81, an artefact of leaving out the entropy of splitting in two); the card's caveat is gone. The bundled replay `glycine-live` and the card's image are from this run.
- **Image builds no longer redo everything when axtb or linus main moves.** The runtime stage declared `AXTB_COMMIT` and `LINUS_COMMIT` at its top, and a stage's build args are part of the cache key of every `RUN` after them: each new linus or axtb commit (several a day) rebuilt every runtime layer from its first `apt-get`, exported all ~18 GB (2.5 min) and pushed them (4 min), so a deploy took ~16 min instead of ~3. The args are now declared just before the `ENV` that records them, so such a commit rebuilds only the small layers from its wheel up. The axtb and linus Rust build directories are now cache mounts, so a new commit recompiles only what changed (linus took 4.4 min from scratch). The first build after this change still rebuilds once.
- **Web: a new landing, a network first.** The first screen (canvas "mepd landing: grow a network") now asks for one molecule (glycine, ethanol, formaldehyde, HCN, *Draw one*, or a typed name or SMILES) and grows its reaction network: a network expansion at 1000 K over 1 min simulated (at room temperature glycine's lowest barrier is ~46 kcal/mol and nothing forms), opened in its live network view. Beside it, a finished network exactly as mepd shows it, not a staged animation: glycine's run (400 species, 1543 reactions; per glycine 0.81 methylcarbamic acid, 0.15 CO₂ + methylamine; 6 h on 2 workers), bundled as the replay example `glycine-live`, which *Open it* plays. Below, the finished networks of Examples. The Learn / Start working / Examples doors are gone; *Open the workbench* (every tool on, into Explore) and the *All tools* switch stay. On phones the picker comes first.
- **Web: every live network says how its numbers were made.** Under the strip, "How this was computed": the structures' level (geometries, TSs, IRCs), the energies the kinetics use (the DFT steering level and how many single points), the energies rates come from as used against those asked for, temperature, simulated time and phase, the barrier the run searched up to (its cutoff less the 10 kcal/mol margin) and the share of material that gets a species grown. When free energies were asked for and the kinetics ran on electronic ones (the explorer turns the whole network electronic when one structure lacks frequencies), a warning says so and what it means: the entropy of splitting in two is left out, so products that are two molecules are under-counted. Timelines carry it (`live_network.method_of`, also in replays); replays recorded without it say so. The landing's glycine card says it too: its rates came from electronic energies, so CO₂ + methylamine is under-counted at 1000 K.
- **Web: the live network reads a run's own record of its energies.** When the explorer records what its kinetics ran on (`steering.kinetics_energy_used`) and the structures whose free-energy correction failed (`steering.free_energy_gaps`), "How this was computed" reports those (a Gaps row: how many, and the steps closed through them) instead of reading the basis off the last frame. The landing's glycine card gives the size of its caveat: recomputed on free energies from the same network (final kinetics only, with the explorer's unreleased fix), CO₂ + methylamine is 0.93 and methylcarbamic acid almost none; a fresh run is pending.
- **Web: a finished network's clock ends when the run did.** Frames recorded after a run finished (a server that first read its end hours later) were stamped from the run's start, so glycine's 6-hour run replayed as 1198 minutes with its answer "held 910 min". A finished run's frames now end at its finish (`live_network.from_job`).
- **Landscape: shares of the starting mass that add up to 100 %, routes as deep as the material goes, and a warning beyond what was explored.** The percentages under the Landscape's states were each new species' final amount over all products, counted per molecule, while the tree stopped 3 steps from the start: at 1500 K on a 1000 K expansion they summed to 65 % (CO, 6 steps away, was never drawn, and H₂ counted where it only looked on). Each state now shows the share of the starting mass (molar masses; mass is conserved) that ends there, each species credited once (to the state its busiest drawn step makes it at, spectators excluded), with a line "Where the starting mass ends: drawn · unreacted · beyond the drawn routes (which species)". The tree follows the flow up to 8 steps deep (at most 28 states, 4 per state), widening and scrolling as it goes, and overlapping barrier labels step apart. Kinetics results carry `coverage` (`mepd.web.kinetics.coverage`): the kinetics-steered expansions behind the network (their temperature, time and barrier cutoff from summary.json's steering, the species their rounds expanded; a mixture's molecules count with it), the barrier crossed at these conditions, and the species holding material that no exploration expanded with their share of the mass. Three levels, from the run's access cutoff less its margin for the method's barrier error (10 kcal/mol, not recorded in summary.json yet), which is all that was searched past for sure: covered (these conditions cross no higher barrier), thin (within the margin only: a step whose barrier the run's method overestimated by more than cutoff − reach was never searched), beyond (past the cutoff). Kinetics and Landscape say so when it is thin or beyond, or when ≥ 1 % of the mass ends in unexpanded species; the Landscape marks those states "unexplored". Manual: Network expansion › Kinetics at other conditions.

- **Web: the manual no longer opens mepd inside mepd.** The Learn drawer shows the manual in a frame, and the manual's "mepd" link loaded the whole app inside that frame, whose Learn drawer could open the manual again, and so on without end. The link now opens the app in the whole tab, and an app loaded in a frame of itself takes over its tab.

- **Ready for PyPI.** `.github/workflows/publish.yml` publishes a tag `vX.Y.Z` whose version matches `pyproject.toml`: it builds the wheel and sdist once, installs that wheel with plain pip on Linux (Python 3.11 to 3.14) and macOS (3.12), runs `.github/scripts/smoke_install.sh` (g-xTB minimization, the Claisen channels quickstart, a missing add-on's exit 2, `mepd web` serving), then uploads the same files by trusted publishing after a maintainer approves the `pypi` environment. The package metadata gained a description, classifiers and project links; the author's email is no longer in it. Install commands that mepd prints come from `mepd.addons.pip_install`, which gives the git form until `ON_PYPI` is set in the release that publishes.
- **Single-ended GSM: down from the top by TS + IRC (`[path_min_inputs] descent = "irc"`, `mepd segsm --descent irc`; on in the web, off in mepd).** Jan: past the top a string's nodes were far apart (about 0.2 Å per node after tiny steps up), because molecularGSM's string optimization re-spaces only its last run. With `descent = "irc"` molecularGSM's growth is stopped once it has gone over a top (a stop file; molecularGSM's next gradient is NaN and it exits by itself, so it works where signals are blocked), the TS is optimized from the highest node, and its IRC is followed both ways with steps as long as the climb's (Sella's mass-weighted step, from the climb's own median, at most Sella's own 0.1: at `ssm_dqmax = 0.8` the climb's would be 2.3). The string is the IRC from end to end. Where the IRC leads back to another conformer of the start, the string starts with one jump to it (`conformer_jump_A`: not searched; geodesic nodes there rose to 23 kcal/mol on the Claisen). Where an IRC stops short of its minimum, geodesic nodes fill the gap, unless they would rise above the TS. Where the way down ends at another conformer of the start, the search splits there (*split at another conformer*; a repeated conformer goes to double-ended GSM), and MSMEP searches SE-GSM's own pieces even when both ends are one molecule. Such a conformer change counts only with its TS within 5 kcal/mol of the string's top: the TS optimization can slide from an unrelaxed top to an unrelated conformer saddle (the Claisen from one conformer: top 55.7, TS 2.3, then a cascade of conformer splits), and the string then takes molecularGSM's own optimization. A step whose TS came from the descent keeps that TS (IRC-checked; no step check, no second TS optimization), also as the first piece of a split. When the IRC does not lead back to the start, molecularGSM's own optimization runs instead (the last run of a long string), as with `descent = "gsm"` (mepd's default, unchanged). Channels still drops a step between two conformers of one molecule unless `--conformer-changes`. In the web a profile that does not set `descent` runs TS + IRC, as its form shows, also one switched to SE-GSM before this change (each job's `inputs/profile.toml` then carries `descent = "irc"`; `profile_form.WEB_PATH_DEFAULTS`). Measured with g-xTB on the laptop. Claisen rearrangement (the web's example), `nnodes = 1000`, `ssm_dqmax = 0.05`: all 12 pairs tried, from four reactant conformers, reach the chair TS (32.82 kcal/mol above the lowest reactant conformer) and give one channel, as with molecularGSM's own optimization, in 1:33 per six pairs (11:58 and 32:26 with `gsm`); at SE-GSM's defaults the same TS and channel in 0:49 (0:45). The string's nodes are about 0.05 Å apart up and down (at most 0.13 Å), plus a conformer jump at each end (3.9–6.7 Å; one more after a return). A 17-atom Reaction-QM pair (RXN 24585, recursive, 1000 nodes / 0.05): the descent's steps are the same in every run (58.4, 50.3, 41.4 kcal/mol); one piece is a stereoisomer change with no bond change, which goes to double-ended GSM and does not repeat: the route's highest TS was 58.4 in three of five runs (7:49–12:05) and 70.8 in two; with `gsm`, 58.4 in 22:15, its route one step short of the product. On 40 Claisen searches (all 10 reactant conformers × product conformers 0 and 7 × both mechanisms, chosen before the run) both find the same two channels, 32.82 and 69.76 kcal/mol (the 37.7 TS conformer of the first included): the IRC way all 40 in 59 min, with 4 off-target exits; molecularGSM's own optimization 39 in 6 h (stopped there), with 64 off-target exits and one route through intermediates (highest TS 85.9). The 5 kcal/mol rule rests on two cases. Every node of the string is a computed structure at the profile's level (Jan, 2026-12-10: the profiles looked insane past the top). Sella stops an IRC side when the force after a step is below fmax, so the climb's own step at `ssm_dqmax` 0.01 could end both sides next to the TS: on a Claisen 1,3-shift the string then fell 91.3 kcal/mol in one 3.7 Å step to the minimized end (dx 0.005: 5 IRC nodes over 0.01 Å; dx 0.01 to 0.1: 6.1 to 6.3 Å down both sides). An IRC side that ends less than 1 kcal/mol below its TS is now taken again at Sella's dx 0.1 (that pair: 144 nodes over 6.3 Å, largest step 6.8 kcal/mol), the minimization of each IRC end is kept as the rest of the way down in place of geodesic nodes (`mepd.minimize(..., path=[])` collects its structures), and the conformer jump before a climb is a gap in the plot. The live view shows one string at a time (Jan: the walk drawn end to end, with diamonds, dotted drops and dashed tails, was hard to read; a recursive search put 81 strings in one walk): numbered chips to pick a string (green: reached the end; struck through: led nowhere), a one-line caption with its bond changes and where it ended, and its own profile from 0 Å to its split. A string stopped by an error is marked so. MSMEP searches split branches in threads, and all of them wrote to the walk's newest string: one branch's growth overwrote another's finished string (a 34-node climb in place of a 124-node TS + IRC string; another drawn 77 kcal/mol low), and strings were left without an ending. Each string now writes to its own entry, under a lock. `mepd/pathminimizers/segsm.py`, `mepd/segsm_discover.py`, `mepd/msmep.py`, `mepd/cli_segsm.py`, `mepd/compute.py`, web form and live view; `tests/test_segsm.py`, `tests/test_public_api.py`.
- **GSES, greedy single-ended search (`mepd channels --method gses`; web: Reaction channels › GSES), in place of MINMAX.** The same loop: sample both ends' conformers, build each one's partner per mechanism, score every built pair by the GFN2-xTB peak of its interpolation, search the lowest; a split path's pieces go through the same choice again. The path search is now single-ended GSM, split first (path_min_method SE-GSM, whatever the profile says; SE-GSM's defaults, command-line settings kept). MINMAX is no longer offered in the web forms or the command's help; `--method minmax` still runs, so earlier runs and their *Sample more paths* keep working. Rounds (`--minmax-rounds`) and their table work for both.
- **Single-ended GSM (experimental, opt-in): a path method, `mepd segsm`, the web method *Single-ended GSM*, and a live view of the strings.** Single-ended growing strings (molecularGSM's SSM mode) driven by the bond changes between two structures (BREAK/ADD lines), split first: where a string stops, its end (or its first intermediate minimum) is minimized and becomes a new minimum, with no TS search there.
  - **Path method** `path_min_method = "SE-GSM"` (Settings › Path method: *Single-ended GSM*; `mepd init --method SE-GSM`): inside MSMEP each pair gets one string from its start; at the end's molecule the path is one step, else MSMEP splits at the string's stop and searches both pieces (the first from the string it already has; `split_points`, an opt-in hook no other method sets). A split point already seen on the branch, or a pair without bond changes, is searched with double-ended GSM. `[path_min_inputs]`: `remap` (off: the bond changes between the two structures as given, in their atom order; on: the fewest-edit mapping first), `split_drop_kcal` (0.5), `max_returns` (2), `nnodes` (30) and GSM's own settings.
  - **`mepd segsm`** and the web method (Transition state card): every (conformer, mechanism, direction) run drives strings from one end; each step found joins Explore as a proposed reaction while the job runs, for *Transition state* to connect. `--mapping given|explore` (only the bond changes as given, or every mechanism SLAPMapper and `--explore-mechanisms` find), `--remap` (off by default), conformers per end, directions. Demo: 2 workers, 2 conformers per end.
  - **Step per node** (`ssm_dqmax` in `[path_min_inputs]`, `mepd segsm --ssm-dqmax`, the operation's form): how far each new node of a string goes (molecularGSM's SSM_DQMAX; default 0.8).
  - **Live view** (the job's live tab): each run's walk as a strip of the intermediates reached, the molecule at any node with its bonds to break (solid red) and form (dashed blue) and their lengths, the energy of the whole walk with each new string replayed node by node (rebuilt from molecularGSM's gradient requests), and one gauge per driven bond.
    - **Path length on the x axis** (Jan: do not normalize the path length): energy and every driven bond's length are drawn against the path's real length, the summed Cartesian distance between consecutive nodes in Å (each pair superposed), over the whole walk. A growing string pushes the axis out, nodes sit as far apart as they moved, the part of a string past its split point is drawn faint, and a dotted drop shows how far the split point moved when it was minimized. The walk strip shows each string's bond changes as red and blue marks (fewer marks per string = closer to the end), the gauges say whether each driven bond moves the right way, and the profile can be scrubbed by drag or arrow keys. Payload: each string gains `arc` (Å per node) and `split.relax` (Å), each growth snapshot `arc` (from the request log's geometries).
  - Tested on two Reaction-QM pairs (campaign segsm-autosplit, 2026-12-08): on a 12-atom pair the steps found, once connected, gave a route 0.33 kcal/mol below a brute-force search at a quarter of its cost; on a 9-atom ring opening a BREAK-only string climbs without a peak and the step is missed. `mepd/segsm_discover.py`, `mepd/pathminimizers/segsm.py`, `mepd/cli_segsm.py`, `static/js/components/SegsmLive.js`; `tests/test_segsm.py`.
- **Channels: Conformer changes** (Jan: "a flag override so that people who do want to study conformer rearrangements can"). `mepd channels --conformer-changes`, off by default: with the same molecule at both ends (same bonds and stereochemistry) the search runs between its conformers. Both ends one conformer (one SMILES twice): one shared pool, each pair of different conformers searched once (reversed pairs and mirror images count once), and every IRC-verified step between two conformers written to `channels/`, labelled with its two conformers (`members.txt`). Two different conformers given: direct, multi-step and off-target steps as for a reaction. Minima are told apart by conformer (snap-RMSD below `--rmsd-cutoff`; mirror images differ); a TS whose IRC ends are one conformer with equivalent atoms exchanged (a methyl rotation) is kept as a degenerate step. Barriers from the lowest conformer. Butane at g-xTB: anti → gauche 3.5 kcal/mol, gauche → gauche' 5.8 kcal/mol (2 searches). Web: the guided setup shows a **Conformer changes** switch when both sides are one molecule (also for two .xyz of one molecule; Draw's Send to Reaction channels reaches it), running on that one structure (no edge to itself); the Results page titles the steps Conformer changes and keeps each pair of conformers its own entry (`conformer_changes` in the result; `RESULT_VERSION` 41). New channels parameter `conformer_changes`; runs without it are unchanged. Manual: `/manual/channels#conformer-changes`.
- **Web: Draw, a tool of its own, with ReShiki.** First in the rail, tagged ReShiki: [ReShiki](https://reshiki.com), a chemical drawing editor by Ameyanagi and ReShiki contributors (MIT OR Apache-2.0, [GitHub](https://github.com/Ameyanagi/ReShiki)), fills the page under a bar that credits it. **Send to** puts the drawing into **Reaction channels** (its one reaction as reaction SMILES in step 1, without drawn atom maps), the **Nanoreactor** (every drawn molecule as the feed, identical ones counted) or **Reaction networks** (the scheme's starting molecules as the molecule to grow from; the drawn reactions are listed, not added). Each destination says why when the drawing does not fit it. The drawing is kept while you use the other tools and across reloads. Their published npm package (`@ameyanagi/reshiki` 0.17.1) is served unchanged from mepd's own origin (`/vendor/reshiki/0.17.1/`, `.wasm` gzip-encoded) and loaded only on the Draw page; it is baked into the Docker image (`MEPD_RESHIKI_DIR`), else downloaded once, checked against its pinned SHA-512 and unpacked safely into mepd's data folder (`mepd reshiki setup [--from FILE]`). The demo never downloads it. Manual page `/manual/reshiki`, a References entry with ReShiki's suggested acknowledgement, and a "?" on the page.
- **Web: the guided channels setup can pair each conformer with its partner built** (Jan: "build product/reactant structures in the frame of the other"). An advanced choice in step 2 (**Advanced: pair each conformer with its partner built**, off by default; every reactant with every product stays the default): each kept conformer with the other end built in its frame (`--pair-from start+end --build-keep-apart` for the comparison; the run searches the chosen built pairs with `--built-pairs`/`--search-built`). From the mechanisms step on, the scene, viewers and paths show the built pairs, each named by what was built from what ("Reactants built from product 1"), and all of them are proposed. On butadiene + ethene, whose lowest conformer (s-trans) cannot close the ring in one step, one run's built pairs found the concerted Diels-Alder TS (26.3 kcal/mol) and another's found only routes in steps: which TS a pair's search reaches varies with small differences in its starting geometries. Hidden channels parameters `built_pairs_from`, `search_built`; switch `build_keep_apart`.
- **Channels: `--build-keep-apart`** (off by default; web: Pairs › Keep broken bonds apart when building). With `--pair-from`, a built partner that breaks bonds (e.g. a Diels-Alder's reactants built from its product) is first minimized with the broken pairs kept at least 3.2 Å apart (a one-sided spring), then freely. Without it, such pieces embedded ~3 Å apart can fall straight back together (butadiene + ethene re-formed cyclohexene) and the build is dropped. On butadiene + ethene, `--pair-from start+end --build-keep-apart` builds the s-cis butadiene over ethene and finds the concerted Diels-Alder TS (26.3 kcal/mol, g-xTB). Default builds are unchanged.
- **Web: Further reading on every page** (Jan: "each page/tab to have some further reading/references link"): a small button that opens the published work the page rests on, with "All references for …" into Learn › References. Reaction channels lists our Stacks pubs (links once released), the Nanoreactor Wang et al., Nat. Chem. 2014, Reaction networks Zimmerman 2013 and Zhao and Savoie 2021; on the tools' pages, their Home cards and their runs, and in the workbench's top bar. One list in `references.py` (`FURTHER_READING`, `STACKS_CHANNELS`), served at `/api/further-reading`.
- **Web: a channel's distinct TS conformers** (Jan: "per channel, if we have multiple unique conformers we should also show them"). A channel (or a route's step) groups TS searches loosely (within 5 kcal/mol and 5 bohr), so it can hold several TS structures; the Claisen's lowest channel holds the chair at 32.8 kcal/mol and a second TS at 37.7. Each result entry now lists its distinct ones (`ts_conformers`: same conformer within 0.1 kcal/mol and matching geometry, mirror images included), lowest first, with how many searches reached each. The channels setup's finished view shows them in the route's step table and as beads above the step's TS in the scene (pick one to see it); the Results tab lists them on the entry. TS structures there draw their forming and breaking bonds dashed, and the scene zooms out as needed to keep a high route and its TS in view. `RESULT_VERSION` 39.
- **Web: the site as separate tools** (Jan: "break it apart into separate websites or tools that target a specific thing"). A rail down the left of every page holds Home, **Reaction channels**, **Nanoreactor**, **Reaction networks** (marked experimental, still usable) and the **Workbench** (the all-in-one app: Explore, Design, every calculation). Each tool keeps its own pages: a channels or nanoreactor run opens without the workbench's lists and tabs, its back button returns to the tool, a finished run's notice opens it there, and coming back to a tool returns to where you were in it. Home leads with Reaction channels, pictured on a real run (the Claisen rearrangement), with the Nanoreactor and Reaction networks beside it; the Nanoreactor and Reaction networks pages list your runs. New addresses `/channels`, `/nanoreactor` and `/networks` (a query such as `?rx=A>>B` is kept), and `#/channels`, `#/nanoreactor`, `#/networks` (`#/channels/new` and `#/reactor/new` still work). The site opens on Home.
- **Web: a finished run on the guided channels setup shows its routes, as its Results tab does** (Jan: "the 3D results are hard to understand and click through ... the Results section has a very good informative explanation of all the multistep routes and channels found, pooled together"). Once done, the scene draws every route to the product (each direct channel and each verified route through intermediates, from the run's result) side by side at their energies, the lowest in front, the selected one with its numbers and TS structures; the panel gives the Results tab's tally, the lowest route, and the routes with their steps (ΔE‡, TS), each with **Open** to that step's entry on the Results tab (`?entry=`). The path searches fold under the list.
- **Web: the guided Reaction channels setup follows its run live in 3D** (Jan: "we don't HAVE to go to the actual page containing the path minimizations"). **Run N paths** stays on the setup: each path search is a chain between its two conformers in the scene, redrawn as it relaxes (images along the line between the ends by their path coordinate, raised by their energy above it; high first guesses level off), with the running and hovered ones bold. Clicking a chain, or **Open** in the list, opens that search on the run's Live tab. The list shows each search's state and highest point so far, then where its TS went (channel and barrier, from the run's own floor) once the run is done; **Stop** ends the searches and still checks the TSs found; **Choose other paths** returns to the chooser with them locked. Every job the setup starts carries `params.guide`, so its page links back (**‹ Reaction channels setup**), and the first step lists earlier setups to continue. The settings panel is now on the left (Jan: "we usually read left to right"). New `GET /api/jobs/{id}/channel-guide/run`.
- **Channels: `--conformer-selection diverse|lowest`**: which conformers a capped pool keeps (most different, the default, or the most stable after the input). `stats.json` records `n_distinct`, `selection` and `n_same_minimum` (conformers minimization merged into a kept one or turned into another molecule, until now only logged) per end. The guided setup offers it beside the cap and shows each end's count at every stage (embedded, in the window, distinct, kept, mirror images merged or added, final): Jan asked for 5 per end and got 5 and 10, from the mirror images an achiral end gains when the other end is chiral.
- **Web: each step of the guided channels setup shows its method and settings**: how conformers are found; how pairs are compared (the four ranking metrics as cards; a comparison made with other settings asks to be redone); and on the paths step, what the order is, each pair's score with its unit, the path-search settings and the level of theory.

- **Web: the guided Reaction channels setup's conformer step, for looking and choosing** (Jan: "hard to really inspect each conformer or even select two of them"; "the stop button also clearly does not work when I realized I kept too many pairs"). **Find conformers** now only samples and minimizes (`--pools-only`); the conformers can then be looked at before anything is compared: the selected reactant and product in two large viewers side by side (turned onto each end's lowest conformer, so stepping keeps the view), each over a strip of every conformer by energy, with ‹ › and **Leave out**, and **Leave out those more than X kcal/mol above their end's lowest**. **Compare N pairs** then compares only the kept ones; **Stop** while comparing keeps the conformers. Clicking a conformer in the 3D scene picks the nearest one on screen (a click on its atoms alone missed about half the time). On the paths step, the selected pair shows its place in each mechanism's order with an **Add** button for each, in place of clicking two conformers in the scene. Conformer pictures come from one offscreen viewer (20 Swaps lose no 3D view).
- **`mepd channels --pools-only`**: stop once both final conformer pools are written (`stats.json` says `stopped_after: pools`). **`--keep-conformers FILE`** (`{"start": [...], "end": [...]}`): keep only these conformers of the final pools, numbered as a run with the same `--start-pool`/`--end-pool` numbers them, applied after the mirror-image merge (sorted; a side not listed is kept whole). Barriers stay measured from the lowest reactant conformer, kept or not (`lowest_energy_before_keep`); a rerun into a folder with paired results and another keep list is refused. Reviewed by melodi-colton-mepd.
- **Web: a guided Reaction channels setup** (`#/channels/new`; the landing's Path scale has a **Reaction channels** button that opens it with the reaction typed there, and **Find its TSs** still runs the default search in one click). Four steps, each one question, with both ends drawn in one 3D scene (reactant conformers left, product conformers right, height = energy above that end's lowest conformer): **What reacts?** (a reaction SMILES, or an .xyz per end; the page checks both sides hold the same atoms and charge, and sets one spin); **Conformers** (one run samples and minimizes both ends, then scores every reactant x product pair under every mechanism; click a conformer to leave it out); **Which bonds change?** (each mechanism drawn on the reactant, bonds that break red and that form green; untick one, or look for more through other molecules); **Which paths to run?** (each mechanism's three closest-fit pairs, as pictures; Swap one for the next, Lock one, or pick your own by clicking two conformers). **Run N paths** searches exactly those, with TS optimization, IRC and channels as before, and opens the run. Each finished step's result shows on the stepper. On the Claisen the guided run (6 paths, 26 s) found the same 3 channels as the full search, the chair at 32.8 kcal/mol from the [3,3] shift's 3rd closest pair. Design reviewed by Fable for cognitive load. Manual: `/manual/channels`.
- **`mepd channels --search-pairs FILE`**: search exactly the listed (reactant conformer, product conformer, mechanism) entries (`{"start", "end", "mechanism"}`, indices into the given `--start-pool`/`--end-pool`), mapping only those pairs for only those mechanisms. A listed mechanism a pair's mapping does not give, an index outside a pool, or a repeated or empty list stops the run; the list is kept as `<output>/search_pairs.json`. `pair_mechanisms.json` rows now also give `end_conformer` (the product pool index) and `wrong_face` (what `--pairs-per-mechanism` ranks last). Web: the channels form gains the total path-search cap (`--max-path-searches`) and a time for path searches (`--search-budget`, in minutes); conformers kept per end and explore mechanisms move out of Advanced. The species preview reports each species' elements.
- **Web: a Nanoreactor setup page** (`#/reactor/new`). List what goes in the box, one row per species: its SMILES (or an everyday name such as water or hydroxide), how many, its charge (read from the SMILES) and its spin; or paste a list (`2 CC=O, 4 O, [OH-], O=O triplet`). The page adds up the atoms, the charge and the box's spin (from the species, the lowest, or a number), with temperature, simulated time and piston squeeze. **Launch nanoreactor** starts the unattended Nanoreactor job and opens it; **Steer by hand** starts the interactive reactor on the same box. The landing's Network scale has a **Nanoreactor** button that opens it with what is typed there, and the right panel's Reactor form links to it with the selected molecules. O₂ (O=O) starts as a triplet, its ground state. Manual: `/manual/nanoreactor`.
- **Web: several Nanoreactor runs at once, and one list of what they found.** The setup page takes several temperatures (`1800, 2200`) and a number of repeats, each packed anew: one run each. **Reactions › Nanoreactor runs** (`#/reactions/nanoreactor`) lists every reaction the session's runs found once, however many runs found it and whichever way each wrote it: the conditions that saw it and how often, how far it got (seen in the MD, refined, a TS), its barrier and ΔE, sortable by barrier, ΔE, times seen or runs. Its TS search is one per reaction. A run still going is listed as far as it has got (every simulated ps). It opens after launching several runs, from each run's results (**All runs, one list**), and from the Reactions tab, which shows for anyone with Nanoreactor runs. The runs and their reactions are stored as before.
- **Web: Start fresh in the Sessions dialog.** One click opens an empty session (named by the time) on the first screen; the session you were in stays in the list as it was.
- **Manual: a settings reference for every calculation** (`/manual/settings`). Each calculation the web app offers, with every setting its form shows (the default it starts from, what it does, when it applies, its CLI flag) and the options of the mepd command behind it that the form leaves at mepd's defaults, e.g. the Nanoreactor's MD time step (0.5 fs), Fermi smearing (3000 K) and wall force (20 kcal/mol/Å); plus the interactive Reactor's MD settings (thermostat, time step, smearing, wall, piston, pull). It is written from the operations registry and the CLI, so it lists every feature of the running version and can't fall behind; before, defaults such as the MD's could only be read in the code. Every calculation form links to its section ("All settings and defaults"), the Reactor card to its own. `mepd/web/settings_ref.py`; `tests/test_manual.py` checks every operation and setting has its anchor.
- **Web: the reactor's events since you last looked, all at once.** Opening a network page bursts them out of the species they started from as small ghosts; each plays its movie and flies into the species it made, which pulses. The burst takes about 4 s. A first visit shows everything so far; later visits show what came since (the browser keeps the newest event seen per run), and so does coming back to the tab while a run works. *All reactions*, beside *Key*, plays them all again. At most 150 at once, a few from each species and those whose product was found first: on the glycine run, 150 of its 1,237 events. Reduced motion shows none. `LiveScheme.js` (`GhostShower`).

### Changed
- **Draw opens mepd's own editor (Design) again; a ReShiki editor button switches to ReShiki's, and mepd editor switches back** (Jan, 2026-12-10: "keep the default drawing option mepd web used to have, and have some button that switches to the Reshiki mode"). Each editor keeps its drawing across the switch; ReShiki's credit bar shows with its editor, and the rail's ReShiki tag under Draw is gone. `DrawTool.js`, `Rail.js`, `explain.json`.
- **SLAPMapper ships inside mepd** (`mepd/_vendor/slapmapper`, SLAPMapper 1.0.0 at commit ea248fd, MIT, license included in the wheel), unchanged, since it is not on PyPI and a PyPI package cannot depend on a git URL. Installing mepd no longer needs git.
- **Python 3.11 to 3.14.** qcopt and every current qc* release need 3.11; 3.10 ran only on an older qc* fork in the lock that nothing tested.
- **qc* ranges:** floors at the versions `uv.lock` tests, caps at the minor after the newest tested (qccompute `<0.24`, qccodec `<0.23`, qcinf `<0.7`, qcdata `<0.25`, qcref `<0.6`), since pre-1.0 minors have broken mepd before (axtb 0.2, qcopt 0.3). A cap widens in a patch release once the suite passes on the new minor. `qccompute[qcengine]` became `qccompute`: that extra no longer exists.

- **Install: a plain `pip install` is a small default that runs everything but ML potentials and OpenMM QM/MM (about 350 MB, was 3.4 GB of wheels for everything).** `pip install "mepd @ git+https://github.com/atomsforhumanity/mepd.git"` now installs the web app, g-xTB/GFN2-xTB (ASE, Sella, tblite, qcopt, and axtb on Linux x86_64, the only platform it has wheels for; elsewhere the g-xTB program is downloaded on first use), atom mapping (SLAPMapper) and template retrosynthesis; before, the bare package had no engine for its own default level. The rest are add-ons: `mepd[ml]` (FAIR-Chem, AIMNet2, ANI and ReactionT5; PyTorch with CUDA was 3.0 of the 3.4 GB), `mepd[qmmm]` (OpenMM, Vina, PDBFixer), `mepd[viz]` (notebooks), `mepd[all]`. The old extra names still install (`web` is everything, the rest are part of the default now). A clone's plain `uv sync` still installs everything, so checkouts and the Docker image are unchanged. A command that needs a missing add-on stops before any calculation with exit code 2 and the add-on's install command instead of a traceback (an ML profile is checked before its engine is made, so `run`, `ts`, `channels` and `optimize` all stop at once); ReactionT5's hint names `mepd[ml]`. Measured in a fresh python:3.12 container from a wheel of this commit: 347 MB downloaded, 81 s; every quickstart in llms.txt, the Python API example (`direct 32.8 kcal/mol`, `connects: True`), `mepd web` and its manual work. pip takes the newest releases of the dependencies rather than `uv.lock`'s, and results differ: the quickstart's Claisen channel search found 2 channels and one failed search, against 4 and none with the locked versions (a pip install constrained to the lock reproduced 4 and none). Pinning only qc*, qcopt and axtb did not close the gap (RDKit, ASE, tblite, NumPy and SciPy also differ), so the README and llms.txt say so and point to `uv sync` for the tested versions.
- **Web: Reaction channels forms, fewer settings up front, Atom mapper shown** (Jan: "too many optional options ... I think choice of atomic mapper should be exposed too"). The guided setup shows, per step, only conformers kept per end and the compute profile; the Atom mapper (SLAPMapper | MAPPA) and Explore mechanisms; searches per mechanism and the level of theory. Everything else sits in one *More settings* fold per step, which counts what was changed (ranking metric and built partners included). The Workbench card shows searches per mechanism, conformers per end, Atom mapper and Explore mechanisms; the rest moved to *More settings* (the fold's new name in every form). UI only: no default and no CLI option changed. A choice whose Python package the server cannot import (MAPPA without `mappa`) is greyed out with the reason and refused at submission (`option_modules`, `unavailable_options`); a comparison made with another mapper asks to compare again.
- **Web: the Reaction channels page after a design review** (Jan, 2026-12-04, with the `better-*` interface skills and a ban list; fixes he picked on a review page). Path cards, search cards and route steps select from the keyboard (a button on each name and step number), so Lock and a multi-step route's TS conformers are reachable without a mouse. Cards wrap at 320 px instead of pushing Swap/Lock/Open out. The panel and the 3D scene use the window's height (the scene was 310 px at 1440×900 with 164 px empty below), and the 3D box stays short at step 1 until there are conformers. Notes and hints are shorter throughout. Screen readers hear one status line instead of the whole panel, the current step carries `aria-current`, mechanism pictures say which bonds change, conformer tiles name their end and unit, the ranking choice is native radios, and the tab title names the step. Contrast: the current step's number in dark mode (2.49:1 to 6.85:1) and the breaks/forms legend (now text with a colour swatch). Mechanisms and routes share one category palette, with dark-mode values. Inputs are 16 px on phones (no iOS zoom).
- **Web: channel, off-target and alternate titles count from 1** (Channel 1, Alternate 1 · step 1) on the Results tab and the channels page, as everything else there counts; folders and entry ids keep 0. `RESULT_VERSION` 40.
- **Web Home: a Blender render of a real piece of reaction network as the page's backdrop, its view moving across the network as the page scrolls** (Jan: "take that actual data, make a beautiful 3D blender render of it, and the scroll should allow us to move gently across different areas of the network"). Glycine's four lowest reactions in the glycine showcase run, each through its real transition state, then two reactions further out; the TSs drawn large with their forming and breaking bonds ("The TSs should be the most understandable part of the networks"), the minima faded, circles behind each structure, the route to methylamine + CO2 in green. On desktops the render stays fixed behind the page and the content scrolls over it, text and cards on the page colour; its camera's whole move spans the page's scroll, and the page ends on the network's second area. A frame sequence per theme (`static/img/home-net/`, separate light and dark renders): the scroll position picks the frame, eased, neighbouring frames crossfaded; the first frame loads first, then every 4th, then the rest, only the active theme's. On phones a band of it sits under the title; under reduced motion, one still. A small button by the render opens its key: what the bond colours and the green route mean, the reactions shown with their TS energies from the run, and a link into the whole network; Escape closes it.
- **Web Home: a real reaction network beside the title, and tool blocks that rise into place as they scroll into view** (Jan pointed to camdl.gov.kh; "we have enough reaction network data ... like the glycine network"). The network is the glycine showcase's finished run as mepd's network view lays it out (`static/home-network.json`: 393 species, each species' structure drawing on its card, the threads in the order species were found, the route to methylamine + CO2). On load it grows in that order and the route draws in; then a pulse now and then runs out along a thread. Still (the finished network) under reduced motion; paused off screen.

- **MINMAX: rounds after the search look for a route whose highest TS is lower (`--minmax-rounds`, web: Rounds after MINMAX, default 4; Sample more paths = `mepd minmax-more`).** MINMAX path-minimizes one built pair per step, the one whose GI + GFN2-xTB peak is lowest, and that score misranks pairs (32 KAIST reactions with every built pair searched: the lowest-scored was the best in 23, the best was within the top 5 in 30). Every TS found, off-target ones included, joins one network between the species at its IRC ends; the best route is the one whose highest TS is lowest. A round first completes the network, as `mepd run --network-completion` does: one MINMAX search between two species found that were never searched as a pair (`--minmax-completion linear`, the default: each with the reactant and with the product; `all-to-all`: any two). Jan: an off-target lower TS can lead to an altogether lower mechanism, and when A → B splits at C and A → C again at D, only C → B was searched to the product, never D → B. Only pairs a lower route could go through are searched (the reactant reaches one end and the other reaches the product without crossing a TS as high as the best route's highest), lowest bound first. Else a round re-searches a choice above the route's highest step with its next-ranked pair (`--minmax-root-as-given`). Stops after the rounds asked, or once no such pair is left and `--minmax-patience` (2) re-choices in a row found nothing lower. A lower route is written as one more channel; results list the rounds. Checked: one round on the oxy-Cope + hydroxide run (13 s) found the anionic Cope step 0.7 kcal/mol lower through the pair scored second. On oxy-Cope without base, MINMAX split at the enol and at cyclopentanecarbaldehyde (highest TS 82.2 kcal/mol, the last step); one round followed the enol straight to the product and found its tautomerization at 57.5 (245 s).
- **Web: Launch nanoreactor can drive its MD with UMA (GPU).** *MD driven by* has UMA, with or without Collide: the run's MD is `mepd reactor-run`'s, on the UMA model the machine has (offline), its reactions found once the MD ends. At most 2 such runs share the GPU; a run with no place on it, no model, or a GPU slower than GFN2-xTB would be (below ~60 atoms, or while another job uses the GPU) runs GFN2-xTB and says why in its log. GFN2-xTB runs of 150+ atoms use 4 threads, as Steer by hand does.
- **Web: Collide in Launch nanoreactor.** The setup page's Forces has a Collide switch beside the piston: every so often two molecules (or two atoms of one) are pulled together, as network growth and Steer by hand do it. Such a run's MD is mepd's own (`mepd reactor-run`, mepd/web/reactor_run.py: LangevinMD on GFN2-xTB or g-xTB through axtb, the explorer's collision pulls and piston), written in the nanoreactor's layout as it goes (the Reactor tab shows it live, pulls included; Stop & analyze ends it early), then analyzed and refined by `mepd discovery nanoreactor --trajectory`. Its reactions come once the MD ends; Run longer refuses it. mepd/discovery is unchanged. Checked: 58 atoms with a triplet O₂, 0.5 ps, from the page: multiplicity 3 in the log, the reaction in the session and the list.
- **Web: the Nanoreactor setup page lets you choose the level of theory.** A compute profile (the same picker as every calculation; the workspace level by default) refines the run's species, reactions and TSs; *MD driven by* picks what computes the MD's forces (the profile's level, GFN2-xTB, g-xTB, GFN1-xTB or automatic); and *Steer by hand runs* picks the hand-steered reactor's method (automatic, GFN2-xTB or UMA). Before, the run always used the workspace level and the reactor chose for itself. The MD now defaults to GFN2-xTB: on 56 atoms (one thread) it ran about 1 min per simulated ps, against 2 for the profile's g-xTB and 4 for xtb's own g-xTB MD.
- **Web: more threads as the box grows, and Steer by hand capped where it stays interactive (240 atoms).** GFN2-xTB (axtb) runs on 1 thread below 100 atoms (threads gain nothing there), 4 from 100, 8 from 200, in Steer by hand and in launched runs on axtb (`mepd reactor-run`). Measured (seconds per MD step at 1/4/8 threads): 120 atoms 0.18/0.11/0.10, 240 atoms 1.40/0.67/0.55, 360 atoms 4.85/2.10/1.59, 480 atoms 11.4/4.35/3.19. Steer by hand now takes up to 240 atoms, the largest box that still makes about 2 MD steps a second on 8 threads (was 500: beyond 240 it crawled; 0.72 fs/s measured at 240 atoms through the web page on the laptop).
- **Web: big interactive reactors run UMA on the GPU, or GFN2-xTB on 4 threads, and start in seconds.** From 100 atoms, on a machine with a GPU, the reactor runs UMA (uma-s-1p2, a machine-learned potential) instead of GFN2-xTB: measured on the laptop's GPU, 480 atoms run 5.7 fs/s with 11 frames a second and a wall change shows in 0.17 s (GFN2-xTB: 0.04 fs/s, one frame every 11 s), the MD starting 15 s after the click. Without a GPU, or with 3 UMA reactors already on it, GFN2-xTB runs on 4 threads from 150 atoms (0.8 fs/s at 240 atoms, was 0.4). The packing's relax stops after 15 s once 10 of its 60 steps are done (the first 100 fs heat about the same): GFN2-xTB's MD starts after 17 s at 240 atoms (was 104 s) and 68 s at 480 (was ~18 min). UMA on the CPU is slower than GFN2-xTB up to 240 atoms, so a reactor asked to run UMA without a usable GPU runs GFN2-xTB and says why. The reactor's header names what it runs; the setup page says what Steer by hand will run at the box's size. Each UMA reactor holds 2.8 GB of GPU memory at 120 atoms, 5.3 at 480. `sandbox.pick_method`, `GET /api/sandbox-methods`.
- **Web: the interactive reactor takes up to 500 atoms (was 120), and a big box shows while it settles.** Its GFN2-xTB MD (axtb, one thread) slows quickly with size: measured on the laptop, about 200 MD steps a second at 30 atoms, 6 at 120, 0.7 at 240 and one every 11 s at 480 (4 threads: 1.7x at 120, 2.6x at 480). Its packing is relaxed (60 steps) before the MD, which took 104 s at 240 atoms with nothing on screen; each relax step is now shown. The setup page says how slow Steer by hand gets beyond 150 atoms.

### Fixed
- **g-xTB on macOS (Apple silicon):** the g-xTB 2.0.1 macOS package leaves out `libgcc_s.1.1.dylib`, which its libgfortran loads, so the program mepd downloads stopped at launch (exit -6) on any Mac without Homebrew's GCC (seen in the publish workflow's first macOS run). mepd now copies the library from Homebrew's `gcc` beside the package's own, or says `brew install gcc` before any calculation.
- **Single-ended GSM: long strings no longer exhaust memory.** molecularGSM allocates every node of a run up front, so `nnodes = 10000004` with 4 workers took about 11 GB per process and the machine ran out of memory (2026-12-08); one run also stops growing after 150 iterations whatever NNODES says. Strings of up to 150 nodes still run as one molecularGSM run, exactly as before. A string allowed more grows in runs of 50 nodes (`[path_min_inputs] window_nodes`), each from the last one's tip with the same bond changes and the energy allowance left (`product_limit` minus the climb so far). mepd decides when it ends: a run that ends normally (past its barrier, flat, out of iterations), the node budget, a run that adds nothing, a plateau, or the string falling 5 kcal/mol below its highest node (a barrier crossed between two runs, which molecularGSM cannot see; the string then ends without molecularGSM's string optimization, `converged` false). A run molecularGSM calls dissociative is grown on, where one run would stop. A run that crosses its barrier with no room left is run again from its own start with 5 more nodes. mepd keeps at most 240 nodes of a long string (ends, the peak and two either side, the newest run, the minima a split could start at, the rest evenly by path length), with path lengths measured over all nodes. For such strings the SE-GSM path method's double-ended fallback gets 50 nodes and an even sample of its seed. The strings kept for reuse (64), the live walks (16), the per-run records (50) and the growth snapshots are capped, and double-ended GSM keeps at most 120 of the live strings it shows (it kept every one: a 70-node string optimized for 10 minutes grew mepd by about 40 MB a minute). Measured on a 9-atom pair (laptop, laptop GSM build; the image's build gives the same strings): at `ssm_dqmax = 0.01`, 427 nodes in 10 runs, 3,032 gradient calls, 45 s; at 0.001, 4,070 nodes in 85 runs; molecularGSM's peak memory 24–37 MB and mepd's 275–295 MB from 7 to 4,070 nodes.
- **Install: `pip install` from git no longer pulls axtb 0.2 and qcopt 0.3.** pip ignores `uv.lock`, so `pip install "mepd[web] @ git+…"` took the newest axtb and qcopt from PyPI. Both releases replaced their Python interfaces (axtb's `Calculator` and qcopt's `minimize`, `find_ts`, `irc` are gone), and every calculation failed with "module 'axtb' has no attribute 'Calculator'". The `discovery`, `gxtb` and `ase` extras now ask for `axtb>=0.1.0,<0.2` and `qcopt>=0.2.0,<0.3`; the lock is unchanged (axtb 0.1.0, qcopt 0.2.0). Moving mepd to the new interfaces is a separate change.
- **Web: Stop on a CREST conformer job answered HTTP 500 on mepd.afh.org** (and Delete workspace while one ran); locally the same code stopped it. A process group that cannot be signalled now falls back to signalling the run and every process under it, an unexpected error while stopping says what it was in the page's notice instead of a bare 500 (and is logged), and deleting a workspace no longer stops halfway when a job will not stop.
- **Web: a live update with a NaN in a path's plot was lost.** A string with one reported node has `x = [NaN]`, which the browser's JSON parser refuses; live plots now carry non-finite numbers as null.
- **Web: guided channels setup showed every conformer at 0 kcal/mol** when the channels form remembered `--pair-from start+end`: the guided flow now always pairs sampled, minimized conformers, takes missing energies from the saved pool, and shows a conformer with none as "–".
- **Web: results say how many TSs make up routes to the product and how many lead elsewhere, instead of red negative-barrier warnings per step.** A later step of a multi-step route lies below the reactants once the route has gone downhill, and an off-target saddle may too; the warnings ("the TS lies below a minimum it connects") were wrong for them and read as errors. Now one line, e.g. "3 TSs on routes to the product (1 direct, 2 in multi-step routes) · 14 lead elsewhere · from 42 converged TS searches"; a warning remains only when the reported barrier itself is negative.
- **Web: a live path search on a box of ions names its species with their charges, not as radicals.** A MINMAX search on hydroxide, Na+, H2O2 and salicylaldehyde showed its step as `O.O[C]1[CH][CH][CH][CH][C]1O.[Na].[O][CH][O]`: whole-box perception (one charge for the box) failed on the separate ions, or named the singlet box with radicals, or bonded a `[Na-]` to five atoms. The live label now names each molecule or ion on its own (metals as cations), with the fewest charges that add up to the box's: `Oc1ccccc1O.[Na+].O.O=C[O-]`. It is a label only: species identity, graphs and results are unchanged (`mepd.structures.fragment_smiles`; the qcinf fix is with Colton).
- **Web: a running job's Elapsed card counts the run's time.** It showed the time when the last stage finished ("3m 42s" beside "Running 23m 58s").
- **Web: a big interactive reactor no longer crawls on UMA when the GPU is busy.** On mepd.afh.org a batch job reserved the node's only GPU (2026-11-28 06:26 UTC), and the server's pod shares it unreserved: UMA took 1.5 s per step at 120 atoms (0.024 s alone; GFN2-xTB 0.13 there). "Automatic" now times a few UMA steps after loading it and keeps UMA only while it is faster than GFN2-xTB would be at that size; else GFN2-xTB, with the reason in the reactor's header. Measured there the same day: GFN2-xTB runs as fast as on the laptop (30 atoms 90 fs/s, 120 atoms 3.75; a launched 56-atom 0.3 ps run ~20 s of MD).
- **Web: a big interactive reactor on a machine without UMA's weights no longer fails.** "Automatic" chose UMA on any GPU, and the server has the image's model (uma-s-1p2p1) but not the MD's (uma-s-1p2), which it then tried to download from the gated repository (401: "UMA failed on the packed reactor"). UMA is now chosen only when a model is on the machine (the MD's own first, else the image's), loaded offline, and loaded before the relax, so a failure falls back to GFN2-xTB with a note.
- **Deploys pull the new image again.** Since 2026-11-24 the cluster's pull secret `ghcr-pull` (a classic token made by hand) was refused by ghcr.io (403), so no new version could start: each deploy waited out its deadline (ErrImagePull) and rolled back, and mepd.afh.org stayed on 3846e2af. The deploy job now writes its own run's registry token into `ghcr-pull` before the rollout (through stdin); it expires when the job ends, after the pull. A durable credential (a bot's `read:packages` token) can replace it.
- **Web: an interactive reactor no longer stops by itself a few seconds in.** Its process is told to exit with the server (PR_SET_PDEATHSIG), and Linux ties that to the thread that started it: the server started reactors from request threads, which are retired after 10 idle seconds, so a reactor was killed then, with no message (2 of 10 in a session's tests, at any temperature or size). Reactors now start from one thread that lives as long as the server; `tests/test_sandbox.py` reproduces it (exit code -15 before).
- **Web: the box's spin is the species' own.** The interactive reactor ran every box at the lowest spin its electrons allow, and the Nanoreactor job passed only the charge, so an O₂ added as a triplet ran as a singlet. Both now run at the molecules' spins added up (two triplet O₂ make a quintet), or at the spin asked for; a spin the electrons cannot have is refused. The reactions found are still refined at their own lowest spin.
- **Web: the Explore tabs show over a calculation and the list of calculations,** so the network is one click from any result. Reaching Explore from a calculation took two clicks on the Calculations bar.
- **Minimizations no longer stall after xtb raises its electronic temperature.** When an SCF failed and GFN2-xTB (or GFN-FF) moved to a higher electronic temperature in the middle of an ASE minimization ("xtb needed a higher electronic temperature for one calculation; recomputing..."), ASE's L-BFGS line search kept the start of its step from the old surface and went on calculating: on a MINMAX search on mepd.afh.org (phenol + CO2 + water) one conformer's minimization took about 3000 calculations instead of about 70 and the job looked hung. Now the optimization restarts from its current geometry, with the steps it has left, as soon as the surface changes; a step that asks for more than 50 calculations is cut off and restarted too (at most 3 restarts, then it counts as not converged). `mepd/engines/ase.py` (`_EvaluationGuard`); `tests/test_ase_optimizer_restart.py`.
- **Web: ticking reaction steps in a result and *Add N to Explore* adds them as reactions, not as loose structures.** Each ticked path through a TS (a channel, a multi-step channel's step, an off-target exit, a TS search's path) goes in as its two ends and the edge between them, as *Add ends + edge to Explore* does for one; before, only its TS was added and no edge. Steps between the same two species share one edge, which takes the lowest barrier among them; a step whose two ends are one species (no edge to draw) still adds its TS. Ticked single structures (conformers, minima) go in as before. `/api/jobs/{id}/import-entries` returns the edges (`edges`) and any step jobs (`step_jobs`); the toast's *Show in Explore* selects them.
- **Web: a reaction added from one step of a result opens that step, not its calculation's best path.** The reaction page (`#/reaction/<edge>`) played the lowest-barrier path of the whole calculation the edge came from, which for a channel search with several channels, or a route's later step, is another reaction than the edge's; its *Calculation ›* link, the barrier in Explore's panel and the Reactions view opened that calculation on its first entry. All now go to the edge's own entry: the player plays its IRC, and the calculation opens on it (`#/calc/<job>/result?entry=<entry>`, a new `entry` in the page address; `openJob(job, tab, entry)`). Edges whose barrier comes from a calculation run on the edge itself are unchanged.

- **Web: the manual no longer opens mepd inside mepd.** The Learn drawer shows the manual in a frame, and the manual's "mepd" link loaded the whole app inside that frame, whose Learn drawer could open the manual again, and so on without end. The link now opens the app in the whole tab, and an app loaded in a frame of itself takes over its tab.
- **Reaction export (Data .zip): the README reads multistep channels as mechanisms, as the Path map does.** It listed each channel as one line with its highest TS ("Channel 2 (multi-step): 40.5 kcal/mol"), so two channels of one mechanism looked like two mechanisms, and neither its steps, its intermediates nor its rate-limiting step showed. Now the README names every minimum by bonding pattern (R, I1, I2, ..., P, with SMILES and its lowest energy), groups channels through the same minima in the same order as one mechanism (A has the lowest highest TS), and gives each channel's steps in route order (an IRC stored product-first is turned round): start, TS and end energies, the forward and reverse barrier of each step, its TS and IRC files, the highest TS in bold. Channels without IRC ends and path tops are listed apart. The zip also carries each intermediate's structure (`structures/minimum_I1.xyz`, ...), `energies.csv` a mechanism column and one row per step, and `reaction.json` the mechanisms. `mepd/web/reaction_export.py` (`mechanisms`); `tests/test_web.py`.
- **g-xTB in implicit solvent (axtb): an SCF that converges only on a retry rung is logged once per kind, then counted.** Each one was a warning line of its own, and a path search on a hard system meets one at nearly every geometry: a live channels run (an aldehyde with a peroxide, in water) printed thousands, burying the rest of its log. Now each kind of retry (which parts, which rung) is logged the first time in a process, and the running total at 10, 100, 1000, ... SCFs. The retries themselves are unchanged (each result still carries its `rungs`).
- **Web image: linus is pinned to e464f5d (the last deployed commit, 2026-11-11) until linus main passes the image's tests again.** With linus main (8f0aa62) the orbitals' closed-shell stability check no longer finds stretched H2's broken-symmetry solution (HF/STO-3G, 1.3 Å, past the Coulson–Fischer point), with the settings linus's docs give for it (`reference: "unrestricted"`, `scf.stability: "always"`); `test_the_closed_shell_check_finds_the_coulson_fischer_point_of_h2` fails and no image deployed. Reported to linus. The pin is one line in `.github/workflows/build-deploy.yml` (`linus_pin`); empty follows main again.
- **Orbitals along a path: the closed-shell stability check runs with linus's new settings.** linus's settings rework (2026-11-12) replaced `restricted` (a bool) with `reference` ("restricted"/"unrestricted") and made `scf.stability` one of auto/off/always. With linus main every frame's broken-symmetry solution was refused, so the check (is a lower unrestricted solution there?) was silently missing from every result; the image's tests caught it (`test_the_closed_shell_check_finds_the_coulson_fischer_point_of_h2`). `mepd/orbital_path.py` now names them as the installed linus does (`reference` and `"always"`, or the old names with an older linus).
- **Web image: the built-in linus steering profile names its memory as the installed linus does.** linus's settings rework (2026-11-12) renamed `memory_gb` to `memory_gib`, and images follow linus main, so the image's own check (one water energy through that profile) failed with "unknown linus keywords ['memory_gb']" and the deploy of b8d626d stopped there; steering with linus would have failed the same way. The profile now uses `memory_gib`, or `memory_gb` where an older linus is installed (it reads linus's own keyword list); still 1.5 per point. Its other settings (`jk = "df"`, `grid = "linus:2"`) are valid in both. `mepd/web/steering.py`; `tests/test_steering_web.py`.
- **Orbitals along a path: open shells and a check of the closed-shell picture, validated on textbook cases.** Open shells run unrestricted: α and β orbitals followed apart (an α | β switch), singly occupied orbitals named SOMO (amber; "• H3" for where the unpaired electron sits), ⟨S²⟩ per frame and a spin-contamination line in What happens; cubes take `spin`. Closed shells (`--stability`, on by default; web "Check the closed-shell picture") also get their broken-symmetry solution at every frame (linus `restricted: False` with `scf.stability`); where it lies lower the frames are hatched ("closed shell fails"), What happens opens with where, the profile shows the broken-symmetry energy dashed, and the card gives the natural orbital occupations (HONO/LUNO, from the unrestricted total density) and Yamaguchi's diradical character. Delocalized π orbitals over three or more atoms read "π C1–C2–C3–C4"; steps followed with an overlap under 0.8 are drawn faded; the start, end and TS labels under the diagram are no longer clipped. Checked against: H₂'s Coulson–Fischer point (HF/STO-3G: unstable from 1.2 Å), twisted ethylene (y = 1.00 at 90°), H + H₂ (SOMO with a node on the middle H), and butadiene → cyclobutene (conrotatory ψ2 → σ; disrotatory ψ2 → π\*, ψ3 → π, ψ1 → σ, closed shell failing mid-path). Tests pin the first three; the manual has the table.
- **Orbitals along a path, on reactions in Explore too.** A reaction found by a network expansion had its IRC on show but no "Orbitals along this path": the calculation only followed up on TS searches and channels runs. Its panel in Explore and its reaction page now offer it. For an expansion's step it follows that step's own IRC (as the reaction page plays it, start to end, on the molecules the step ran on, with their charge and multiplicity), also while the expansion runs; the run is listed with that reaction's calculations. For a reaction whose barrier comes from a TS search or channels run, it follows that run's path. The step-path reading is shared with `/api/edges/{id}/step-path` (`step_check.edge_step`).
- **Orbitals along a path: a calculation, with its own viewer.** Under any path of a finished TS search or channels result, "Orbitals along this path" picks a DFT level (linus: 12 functionals, 12 basis sets; default ωB97X-D3BJ/def2-SVP) and a number of frames (41). `mepd orbitals` (new; `mepd/orbital_path.py`) runs a single point per frame (each SCF started from the frame before's orbitals) and keeps each frame's Molden file. Each orbital near the HOMO–LUMO gap is followed from frame to frame by its overlap (analytic, drift taken out, matched one to one), not by energy order, so it keeps its character and its sign through a crossing. Each orbital is named from Mulliken shares and overlap populations: σ/π/σ\*/π\* between atoms bonded at that frame (π when both atoms' p parts lie across the bond), lone pairs, lone-pair combinations of unbonded atoms. A few sentences say what happens: the HOMO's and the LUMO's journeys (start → TS → end), filled orbitals that end up empty, orbitals that turn into others, and the largest moves to the TS. The page shows the correlation diagram (energy profile on top, filled solid, empty dashed, gap shaded; click a line, drag across, keys) beside the chosen orbital in 3D, with the camera facing across the reacting atoms. Results come in frame by frame while it runs. On the SN2 Cl⁻ + CH₃Br channel (41 frames, 32 s): HOMO n Cl6 → n Br2,Cl6 at the TS → n Br2; LUMO σ\* C1–Br2 → σ\* C1–Cl6; σ C1–Br2 becomes σ C1–Cl6. linus Molden files are read as normalized primitives (orthonormal to 1e-13 in def2-SVP and def2-TZVP). The Orbitals manual page has a section on it.

- **The xtb engine computes GFN2-xTB in axtb, in this process, by default.** `engine_name = "xtb"` gets a `backend` choice (`[xtb_engine_kwds] backend`; the profile form's xTB settings): "axtb" computes GFN2-xTB with `axtb.Calculator("gfn2")` in xtb 6.7.1's conventions (no program start per call, analytic Hessians), "xtb" runs the xtb program; automatic (the default) is axtb where it is installed. GFN1-xTB runs the program (axtb has no GFN1), and so does every calculation with point charges (electrostatically embedded QM/MM): axtb has no embedding. Each SCF starts from GFN2's own guess, as the program's does, so repeated calls give the same bits (axtb's default start, the previous geometry's wavefunction, moved results by ~1e-9 Eh); hot MD's `reuse_scc_guess` keeps the previous one. The program's SCC ladder is kept: an SCF that needs Fermi smearing is retried at 1000 and 3000 K, and that temperature is held from then on. The g-xTB engine with `add_gxtb_flag = false` (GFN2-xTB) now runs in axtb too, instead of refusing ("axtb computes g-xTB only"). Checked against the xtb program on 7 structures (neutral, charged ±1, a doublet, a triplet, a 16-atom TS region, a planar molecule) and 2 in ALPB water: energies within 1.7e-10 Eh and gradients within 1.6e-9 Eh/bohr of both the 6.7.1 release (the web image's) and g-xTB's 6.7.1 build. axtb's analytic Hessians agree with finite differences of its own gradients, and of g-xTB's build, to 3.8e-4 Eh/bohr² or better (the finite-difference error). The 6.7.1 release's finite-difference Hessians differ by up to 2e-2 Eh/bohr² for the methyl radical and planar water: its gradient leaves out a term for atoms sharing a coordinate (xtb PR #1208), which axtb and g-xTB's build include. A minimization (formic acid), and a TS optimization with an IRC (HCN to HNC, one imaginary mode at 1426i cm⁻¹, IRC ends HNC and HCN), give the program backend's results to 1e-10 Eh, 8x faster. Records in `runs/web-xtb-axtb/`.
- **Web: the steering level is in plain sight.** A network expansion's "Steer with the profile" is no longer under Advanced: it shows whenever the expansion steers by access. The job page and the Method chips name it ("steering linus · ωB97X-D3BJ/def2-TZVP (built in)", or "none (the run's own level)"). The Profiles page lists mepd's built-in linus profile after the workspace's, read-only: its settings and TOML can be read, and Save as… copies it into a profile of your own. The profile form knows the program `linus`.

- **Explorer (async): a run stops once its predicted products have settled ("settled").** An async expansion ran until the kinetics asked for nothing more, the time budget or the species cap: in the last scoreboard check (40 runs, 8e1ef03) 13 ended converged, 12 on 400 species and 15 on 1800 s. It now also stops, with what it has as on the time budget, when the seed's proposals are back and every reaction they proposed has been searched (its fast TS, and its path search if that failed), no steering single point is out, and no populated product's ratio to another (RT ln at the kinetics temperature; a product is a non-seed species with at least 1 % of the non-seed material at the kinetics' end) moved by more than `--settle-kcal` kcal/mol over the last 30 s and the last 10 live kinetics. **Off by default** (`--settle-kcal 0`) until it passes a cluster gate: a settled answer can still come before the search of a structure that changes it. 0.3 is the tested value. The rule was chosen by replaying 320 recorded scoreboard runs (sb-t22, sb-t24, sb-t27, sb-n85, sb-t28, sb-t24iso, sb-t27iso) from their live kinetics and job logs and scoring each stop against experiment as the scoreboard does: stopped there, no run lost a channel or got further from experiment, and 5.7 of 115 run-hours (5 %) were saved, most in acetic acid (52 %), formic acid (15 %) and methyl formate (7 %); cb_diester, cp_mbl and isoprene + methyl acrylate saved nothing. Rules on the live kinetics alone stop much earlier (27 % saved with a 300 s window) but lose channels: the exo adduct of furan + maleimide, which a path search of the seed's finds after minutes of a steady endo-only answer, and the meta adduct of isoprene + methyl acrylate, whose answer turns when the DFT steering single points come back.
- **Web on touch screens: a swipe on a 3D view scrolls the page.** The molecule viewer took every touch to rotate, and on a phone it fills the middle of the selection panel (and of result pages), so most swipes scrolled nothing. A cover now passes swipes to the page; a tap on the view turns rotating on ("Tap to rotate"), Done turns it off. Mouse screens are unchanged.
- **Web: the selection panel scrolls as one, on every screen.** Its name, 3D view and details took up to 55 % of the panel with a scroller of their own, leaving the tools (and their forms) a narrow strip below; they now scroll away with the tools, and the panel's head stays on top. (Phones got this for the bottom sheet first.)
- **Web: Retrosynthesis is no longer offered for a complex.** It plans routes to one molecule, so on a complex it always failed ("the target must be one molecule").
- **Web on phones: a calculation can be started again (network expansion included).** The selection's bottom sheet kept its name, 3D view and tabs pinned and gave the tools a ~130 px strip at its bottom, under the Calculations bar: a swipe on the sheet moved nothing, so tools such as Network expansion, and their Run button, were out of reach by touch. On phones the whole sheet now scrolls (its header stays on top).
- **Web: a molecule added again is no longer stuck "optimizing".** The second copy's minimization relaxes onto the conformer the molecule already has, and that path never cleared the status, so every calculation on it was refused ("still being optimized") for good. A finished minimization now settles the status unless another one still works on the structure, and a stale status with no minimization queued or running settles when a calculation is asked for (workspaces already stuck heal themselves). Tests: `tests/test_readd_optimizing.py`.

- **Web: a finished network expansion's end holds the run's own final species and amounts.** The last live kinetics can predate a run's last species: on isoprene + methyl acrylate the meta adduct's mirror twin (a fifth of the material) came after it, so the live network's end showed 81 % of the material. The end now takes the species and final amounts from summary.json, virtual mirror images counted with the species they mirror.
- **Web: mid-run, the live network showed no route to the main product** of runs on develop's explorer: a frame kept its 90 steps lowest barrier first, and the steps whose TS lies below one of its ends (negative "barriers") filled them, so from a few minutes in a methyl formate run showed only those. They now rank after the real ones. Also: a finished run's last moment is timed when it ended, not when it is looked at; a species an IRC end made is drawn while the run is on (it was a broken image until the run wrote its species).

- **IRC frames are aligned on the center of mass, mass-weighted (mepd#35).** Sella's IRC steps in Cartesians with rotations left in, so mepd took the rigid drift out of each branch by fitting every frame onto the one before it. It superposed geometric centroids with an unweighted Kabsch rotation, but an IRC step is taken in mass-weighted coordinates and keeps the center of mass: when a light atom moves (an H transfer), the centroid moves and the center of mass does not, so the fit added a rigid shift to every step instead of removing one. HCN -> HNC at GFN2-xTB (Sella IRC from the TS, 42 frames): the rigid share of each step's mass-weighted length was a median 0.67 with the old fit and 0.0000 with the new one, and the center of mass drifted 1.0 bohr along the path against 7e-9 bohr. The fit now superposes the centers of mass and rotates by mass-weighted Kabsch, with ASE's masses (Sella's), as qccodec's Sella IRC does. Energies and barriers are unchanged (53.20 / 73.23 kcal/mol either way); frames, arc lengths, frame-to-frame RMSDs and comparisons of IRC frames with the TS change. Only IRCs through ASE/Sella (`ts_optimizer = "sella"`, ASE and MLIP engines, solvated or forced engines) were affected; qcopt's IRCs were not aligned this way.
- **Web: the reactor's events since you last looked, all at once.** Opening a network page bursts them out of the species they started from as small ghosts; each plays its movie and flies into the species it made, which pulses. The burst takes about 4 s. A first visit shows everything so far; later visits show what came since (the browser keeps the newest event seen per run), and so does coming back to the tab while a run works. *All reactions*, beside *Key*, plays them all again. At most 150 at once, a few from each species and those whose product was found first: on the glycine run, 150 of its 1,237 events. Reduced motion shows none. `LiveScheme.js` (`GhostShower`).

### Changed
- **Web: the live network is mostly the network, grown from the start.** One bar holds the run's name, clock, size, the reactor's MD and *How computed*; the network fills the rest of the screen. Instead of a column per reaction from the start, with piles of dots above, the start sits in the middle and every species found sits beside the one it was found from, tied to it by a thread, packed into the stage's shape. A species gets its structure where it stands once it holds material or lies on a route to a product, and keeps it, faded, when it no longer does. The layout grows frame by frame and keeps each place with the time it was taken, so a replay shows every moment as the run had it, scrubbed either way, and early frames fill the stage too. What forms sits beside the network at a fixed size, with *Molecules / Mixtures*; hovering a row picks out its structure. On the glycine run at 1440×900, structures, dots and rows cover 45 % of the stage at the end (23 % with columns) and 32 to 51 % during a replay (11 to 27 %); the page holds about 750 characters (2,360 before this rework) and no longer scrolls. The method note, the key, the work done and the reactor's products open on demand; the electronic-energies warning is a chip, *Electronic energies*, and one line in the note (a frequency calculation failed, or is not done yet). The strip's copy of the leading products (and its sparkline) is gone. The landing's Network picture shows this view.
- **Web: the reactor's events (the ghosts) are drawn at a fixed size on screen whatever the zoom (about 90 px across, 115 px with their ring), five at a time, inside the view and never stacked, and a replay plays them.** A replay used to step from frame to frame and look only 10 s back, so it never showed one (on the glycine run none of the 1,237 events fell in that window); it now plays the events its clock passes. A finished run opened at its end no longer marks every structure as new, the electronic-energies chip waits for the first step (before it nothing runs on either energy), and a benchmark's selectivity gauge no longer runs into the title of what forms.
- **Web: the landing shows the three scales mepd works at: a molecule, a path, a network.** It led with growing a network, so a visitor who wanted transition states could take mepd for a network tool. Under the title "Minimum Energy Path Dynamics (MEPD)" is one row, small to large, each a picture of a real run's own page (a click opens it), one line and one action: Molecule (the SN2 TS page's 3D view in Orbitals › Fragments, chloride's HOMO meeting bromomethane's σ* LUMO, overlap 0.16; its *Open* turns that view on; *Draw a molecule*), Path (the same page's diagram, where the first path search's frontside TS at 53.2 kcal/mol sits beside the backside one sampled after it at 8.6; a reaction SMILES box starts Reaction channels on that reaction) and Network (glycine; a molecule box grows its network, hot as before). Method details moved into hover text. The SN2 example's tag gives the barrier its TS page shows (8.6, from the lowest reactant geometry either search found; the channels run alone measures the same TS from its own, 0.7 kcal/mol higher, and reads 7.9). An example's *Open* lands on the calculation it shows and opens the copy made before when that still has it (`POST /api/examples/{slug}/open` takes `reuse` and `job`; `showcase_tool.existing_copy`), so clicking around no longer uses up the demo's sessions. `showcase_tool.pack` leaves out an Orbitals run's orbital cubes (rebuilt on demand).
- **Image: axtb pinned to v0.1.2 (675f523), the last commit deployed.** CI followed axtb's `main`, which is now the 0.2.0 release (65d0f64), built for the final qc* releases; on mepd's pre-port locks the image's check reported axtb missing and the build failed (run 44644328039; nothing was deployed), and linus's axtb-d4 patch went unused. The workflow's `axtb_pin` and the Dockerfile's `AXTB_COMMIT` default now name v0.1.2, as `linus_pin` does for linus. Unpin when mepd takes the new qc* stack.
- **Image: linus is read from `atomsforhumanity/linus-develop`.** linus's private development repository was renamed from `atomsforhumanity/linus` (2026-11-19), and that name now goes to linus's public release repository, which holds only release cuts. The CI workflow's `git ls-remote` (deploy key and token paths), the Dockerfile's `LINUS_REPO` and token clone, and the deploy READMEs now name `linus-develop`, so builds keep following linus `main` (still pinned to e464f5d) and don't clone the public cut. The deploy key and token moved with the repository; no secret changes.
- **Web kinetics: with free energies, a step adopted from an expansion gets its own TS's thermal correction.** `mepd.web.kinetics.ts_geometry` looked for a TS geometry only where a TS search keeps one (`ts*.xyz` with an `.energies` file); an expansion keeps its steps' TSs as `ts/<label>.xyz` with the energy in the comment line, so every such step fell back to the thermal correction of its separated reactants ("TS geometry not found" on the Kinetics page), which leaves out the entropy cost of bringing two molecules together. It now reads those files too. Free-energy barriers of expansion steps on *Analyze › Kinetics* change accordingly: up for a step of two molecules (by the association cost, about 10 kcal/mol at 298 K), and also up for a step found in a box with another molecule beside it, whose whole-box TS pays for that molecule's lost translation (the explorer's own kinetics count such a step without it; the workspace's do not, see `docs/add-molecule.md`). `tests/test_addmol_web.py`.
- **Channels `--explore-mechanisms`: the mechanism search runs once per reaction, and SLAPMapper's own mechanism is not listed again.** `explore_mechanisms` reads the two bond graphs and SLAPMapper's mappings only, yet ran for every conformer pair (1.2 s of the 1.8 s a 34-atom pair's mapping took, 512 to 1800 pairs per reaction): its answer is now kept per process. A mapping that is SLAPMapper's own with the reactant's atoms renamed by a symmetry of its bond graph (acetone's other methyl) was listed as `explored: <the same bonds>` and given three path searches whenever the symmetry group exceeded the 200 variants kept per mechanism; it is now left out and its place goes to the next mechanism in the ranking. `mepd/atom_mapping.py`; `tests/test_atom_mapping.py`.
- **Channels `--explore-mechanisms`: the mechanism search runs once per reaction, and SLAPMapper's own mechanism is not listed again.** `explore_mechanisms` reads the two bond graphs and SLAPMapper's mappings only, yet ran for every conformer pair (1.2 s of the 1.8 s a 34-atom pair's mapping took, 512 to 1800 pairs per reaction): its answer is now kept per process. A mapping that is SLAPMapper's own with the reactant's atoms renamed by a symmetry of its bond graph (acetone's other methyl) was listed as `explored: <the same bonds>` and given three path searches whenever the symmetry group exceeded the 200 variants kept per mechanism; it is now left out and its place goes to the next mechanism in the ranking. The same holds between explored mechanisms: a relay from acetone's other methyl is the relay already listed (9 and 10 of the 20 explored mechanisms of two enolisation steps beside L-proline were such copies, each with its own path searches finding the same transition states). `mepd/atom_mapping.py`; `tests/test_atom_mapping.py`.
- **Channels: the mapping stage does each piece of work once per conformer pair.** Per pair and mechanism, snap ran twice on the same aligned end (for the symmetry variants, then for its picks), the reactant's bonds, symmetry classes and automorphisms were perceived again for every mechanism, and the reordered product of every symmetry variant (up to 200) was built although snap reads the first. Each is now computed once per structure, and a variant's product is built when asked for. Same mappings, byte for byte, on three 31–34-atom steps beside L-proline (512–1800 pairs, 21 mechanisms; `pair_mechanisms.json` and every mapped product compared); with the change above the stage went from 192 s to 54 s, 199 s to 51 s (6 workers) and, on the C–C step, from 117 s to 52 s on 32 threads.
- **Explorer, free-energy kinetics: one transition state gets one thermal correction, whichever run found it.** The same TS, found by several runs with the same electronic energy, was recorded with corrections 1.5 kcal/mol apart (a soft mode) and up to 31 kcal/mol apart (counted as different molecules). With `--kinetics-energy free` (the default):
  - **A TS counts as what it was optimized on.** Every TS search writes that into the TS file's comment line (`optimized_on=whole`, or the atoms of its subsystem) and the correction counts it: the whole box as one molecule, or the subsystem with each spectator apart. Before, the molecules were read from bond lengths of the step's ends and of the TS and could differ between copies of one TS. A file without the record counts as before, and the step's record says which (`ts_energy_terms.counted_as`). This also brings back corrections the staged procedure computed in its TS jobs and then did not find (they were stored and asked for under different keys), so fewer steps are closed provisionally.
  - **The Hessian is taken at the saddle.** The molecule a TS optimization produced is converged to 1e-4 eV/Å before its Hessian (the searches stop at 0.001). The result is used only if it is still that TS: its energy within 0.05 kcal/mol of the given structure's and exactly one negative mode; otherwise the Hessian is taken at the geometry given, and `counted_as.saddle` says so.
  - **A whole-box TS with a molecule that takes no part also gets a TS on the other molecules** (`<label>_sub`, the same pair, IRC-checked), and the molecule kinetics count the two as one TS, through the subsystem TS, unless the bystander is in contact with the reacting atoms. A job that keeps nothing says why in the job log and in `steps_removed`.
  - **Electronic-energy kinetics are unchanged** (`--kinetics-energy electronic`: the same summaries as before on the deterministic test expansions); the TS files carry the new comment either way.
  - **Known limits.** The second TS is made only by the async queue, and without a clash check: it may sit within a spectator's room, which its count does not depend on. A whole-box TS imported with `--known` without its `_sub` gets none. A TS whose tighter convergence changes its energy by more than 0.05 kcal/mol keeps the geometry its search left (its search had not reached the saddle). How a mode of a few cm⁻¹ is counted is not changed.
  - Also fixed: `--resume` after a kill stopped with `EnergiesNotComputedError` when a fast TS had been written after the last saved state.
  - Manual: *Network expansion › What a run records*. `mepd/discovery/free_energy.py`, `network_expansion.py`, `horizontal.py`, `molecules.py`; `tests/test_ts_counted_as.py`, `tests/test_free_energy_saddle.py`; `benchmarks/diagnostics/thermo/`.

- **Benchmarks: the scripts no longer name one machine's folders.** The cluster scripts (`bench.py`, `gate.py`, `capreport.py`, `contention.py`, `schedule_check.py`, `settle_compare.py`, `pair_compare.py`, `follow_branch.sh`) keep their runs (`afh/`) and scores (`results/`) under `$MEPD_SCOREBOARD`, or `scoreboard/` in the repository when it is unset. `known/afh_known.py` reads `$MEPD_SCOREBOARD_REPO` (default: this checkout) and `$MEPD_RECORDER_DIR`, `diagnostics/f0007_table.py` reads `$MEPD_F0007_FREE_ENERGIES`, `diagnostics/rerun_f0008.sh` needs `F` and `REC` set, `known/identical.py` runs the Python it was started with, and usage lines say `python`. Set `MEPD_SCOREBOARD` to keep using an existing scoreboard folder.
- **Benchmarks: the ORCA steering profile and the DFT ladder no longer name one machine's ORCA.** `benchmarks/orca_steer.toml` and `benchmarks/diagnostics/dft_ladder.py` left the program to `mepd.engines.orca`, which finds it by `$MEPD_ORCA`, `/opt/orca/orca` (the cluster images) or `orca` on PATH, as every other ORCA calculation does. The path they named exists on no machine the benchmarks run on, so no run changes.
- **Web: Network expansion on several selected molecules grows one network from all of them together.** It used to start one expansion per molecule, each alone, so they could never react with each other (the card said to build a complex first). Now one run starts from their complex: the one already in Explore with exactly those molecules if there is one (e.g. docked), else the molecules packed side by side (`mepd.complexes.packed`), added to Explore as the seed node; the explorer minimizes its seed first. Its spin is the lowest (two radicals start as a singlet). A preview (Show command) adds nothing. Hessian sampling and basin hopping still run once per structure: they displace the seed as given, and a packed complex is not a minimum. A transition state among the selection is refused.
- **axtb: a Hessian at a geometry this process just computed one at is not computed again.** `axtb_backend.hessian` keeps the last 8 Hessians by molecule, settings, threads and geometry (to 1e-10 bohr; a structure read back from its xyz file, 17 digits, is the same one). A TS search's frequency check and the thermal correction of the same TS, read back from its file in the same job, now cost one Hessian instead of two (team30: about 3 Hessians per TS search, 13 % of a scoreboard run's work in all). The correction equals a fresh Hessian's within axtb's own call-to-call spread (two fresh corrections of formamide differ by 3.5e-9 kcal/mol). The IRC check, another job and process, still computes its own.
- **Channel searches: the atom mapping's GFN2-xTB runs in axtb, in this process.** snap-gi-xtb ranked its interpolations with the xtb program, one program start (~10 ms) per frame: 6.5 % of a scoreboard run's work (team30). It now uses axtb's GFN2-xTB in xtb 6.7.1's conventions where axtb is installed (the program otherwise, as before). On a formic acid interpolation up to 0.55 Eh above its start the energies agree with the program's to 5e-11 Eh at the start and 1.5e-9 Eh (1e-6 kcal/mol) along the hardest frames, the program's own SCF convergence; 40x faster there.
- **Web: molecules that share a formula are told apart in plain words** (the live network's lane, strip and table, a network expansion's and a Reacting mixture's). A molecule without an everyday name reads as its formula and, when another of the run shares it, only as much as tells them apart, from its graph and the stereo its geometry gave it: endo or exo, E or Z, where a ring's two substituents sit ("1,4-isomer"), open chain or the ring's size and make-up ("6-ring", "5-ring with O"); failing those, its SMILES. Isoprene + methyl acrylate: "1,4-isomer, 6-ring" and "1,3-isomer, 6-ring", where both read "C9H14O2".
- **Web: a Reacting mixture shows its feed before its first merge**, with the seeds' reactor events playing on it, in place of a placeholder.
- **Web: the live network says what forms per molecule, not per box state.** A species is a whole box (every molecule of the start, reacted or not); the outcome lane now shows the five leading molecules, each with how much forms per starting box at the end of the simulated time, counted over every state that holds it ("per methyl formate: CO 0.99, methanol 0.92, formaldehyde 0.08, H2 0.07"; "per starting pair" for two starting molecules; never a percentage, since 2 H2 in a box count twice), and the strip the top three and what is left of each starting molecule. Molecules are told apart by the stereo of each species' geometry (the explorer's SMILES carry none, so endo and exo adducts read the same); a molecule and its mirror image are one when the run counts mirror images, as its kinetics do. A toggle shows the outcomes as whole mixtures (the box's states, as shares of the starting boxes); the Table view lists both; a Reacting mixture reads in mol per mol of feed. The columns say in plain words how many species are how many reactions from the start.
- **Web: the live network is a growing reaction scheme** (a network expansion's page and a Reacting mixture's). Left to right by steps from the start: a species gets a cell with its structure once it holds 2 % of the largest amount, lifting out of its column's pile of what was explored (one dot per species found), and routes read left to right, start to product. An outcome lane at the right holds the three leading products with their amounts as a share of the start (and a benchmark's selectivity, validation only). A strip on top says the run time against the budget, what the explorer does now in words, the counts, the leading products and how long the answer has held, the steering level, and opens the Reactor MD. Steps are coloured by their half-life at the run's temperature against the simulated time (the fixed 10/20 kcal/mol bands made every step red at 1500 K, and failed colour-blind checks), routes in their product's colour. Arrivals grow from where they were found, searches march between their two species, and the reactor's reaction events show as faint ghosts of their movies (click one for the full movie), caught by a species only when that is verifiably what the event made (its products at its own MD frames are that species' molecules, compared as the network compares species); none of it moves under reduced motion. Nothing placed moves except to keep a route reading left to right, so a replay and the live run look alike (the old page laid everything out again every 4 s). A Table view lists every species; the Look closer doors, the reactor's products and the corrections are below. Polls ask only for the frames they lack (`?since=`).
- **Web: hover cards in the live views are always fully visible.** A species', step's or reaction's card sits beside it on the side with the most room, never over it, inside the page; it stays open while hovered, focus opens it, Escape closes it, a tap pins it.

- **Explorer (async): the seed's own reactions start before any other work in the queue.** A job on a pair with the seed (species 0) -- its fast TS, its path search's pieces at every depth and their leaf TSs, but not its steps' conformer pairs -- now starts first, ahead of steering single points, IRC checks, channel sampling and every other pair's TS search; before, path-search pieces had the queue's last rank (3), behind all of those. In the 320 recorded scoreboard runs a seed piece ran a median 2-18 s per system but waited up to 1749 s (F0007: median 970 s; methyl formate: 90th percentile 868-923 s). Of the jobs that started while a seed piece waited over 60 s, 97 % had a lower rank (fast TSs 48 %, IRC 33 %, steering 11 %, channel sampling 7 %); pieces and proposals queued earlier were 2 %, and those that started though queued later (the seed piece held back until material reached one of its ends, `relevant`) 1 %. The settled stop waits for these searches: replayed with each seed job starting the moment it was queued, it would save 22 % of run time instead of 5 % (methyl formate 82 %, acetic acid 86 %, furan + maleimide 26 %, isoprene 5 %, F0007 4 %). What is computed is unchanged, only the order.

- **Explorer: a Nanoreactor propose job minimizes and Hessian-checks its products on all the workers it holds.** In the async queue a species' proposals are one job that holds `width` workers (all of them with the default `--workers`, 32 in the scoreboard). After its MD it minimized every product on one process, and Hessian-checked each (`--validate-minima-with-hessian`) one after another, while the other 31 workers sat reserved and idle: the queue's engine share (`horizontal._CoreShare`) was the cores per busy worker, so a job holding all 32 got 1. In scoreboard batch sb-t24 (80 runs, 32 workers) that phase was 52 of the runs' 954 worker-hours (5.5 %), 13-16 % in acetic acid and furan + maleimide; the seed's took a median 20 s (34 s at most) of the 190 s before anything else could start, and in all it was 6 % of the time to settle (median of 68 settled runs). The share is now the cores per busy worker times the workers the job holds, so the minimizations run `width` at a time, and the Hessian checks too (in forked processes, as the minimizations; the live view still counts them). What is computed is unchanged: the same products, minimized and checked the same way (pinned in tests). Jobs that hold one worker get the share they had.

- **QCCompute engine: local qccompute runs.** `engine_name = "qccompute"` (a program run through qccompute on this machine, e.g. `program = "linus"`, whose codec runs in process) failed with "Unsupported compute_program='qccompute'. Only 'chemcloud' is supported." It now runs each input in turn, and its energies are energy calculations: before, `compute_energies` computed gradients for them (on ChemCloud it still does). This lets a profile steer with linus, e.g. `engine_name = "qccompute"`, `program = "linus"`, `[program_kwds] model = {method = "wb97x-d3bj", basis = "def2-tzvp"}`, `keywords = {jk = "df", grid = "orca:2", threads = 1, memory_gb = 3}`: on 42 species and TSs of six benchmark systems it gave TS-TS energy differences within 0.11 kcal/mol of ORCA 6.0.0's wB97X-D3BJ/def2-TZVP RIJCOSX, 3.8 times faster on 22-25 atoms at one thread.

- **Web: a network expansion of a box of molecules reads clearly.** A species of several molecules (a whole-state species such as `C.C.C.N.N.O.OO.[H][H].[H][H]`) is drawn in the live and final network, the job's kinetics table and its Path searches by the molecules that differ from the run's start (species 0), as a multiset difference of their SMILES: each changed molecule once, with its count when repeated, and a muted line for the rest ("+ unchanged: 3 CH₄, 2 NH₃, H₂O"). Species drawn from their geometry (no SMILES fits) do the same by molecular graph. The start itself and single molecules draw as before; the tooltip keeps the full SMILES. Each step's views (its own path and energy profile on the reaction page, its TS and IRC on the job's Results, a reaction thumbnail) show only the molecules its path search ran on: the explorer's own `network_expansion.subsystem` of the step's two ends (`free_energy.step_ends`), atoms numbered as in the whole box; all atoms when there is no cut (every molecule reacts, QM/MM, restraints). Energies are unchanged, and adding a TS or IRC frame to Explore still adds the whole box.

- **Web: what a Nanoreactor propose job is doing after its MD.** The live network's Now list shows each running propose job's phase with counts: "MD: 2/3 trajectories done", "minimizing 37 products", "Hessian checks 5/37". After the MD the same job minimizes every product and Hessian-checks each, and showed nothing but its label meanwhile. The job writes its phase to `live/propose_<species>.json`; its results, order of work and scheduling are unchanged (pinned in tests).

- **Web: a step whose TS lies below one of its own ends no longer shows as that reaction's barrier.** About 1 % of an expansion's steps (unverified, never IRC-checked) have a TS energy below an end species' (a negative `barrier_kcal`, under -0.1 kcal/mol). The live and final network now draw them as steps with no barrier ("TS below its ends: not this reaction, unchecked", without "unchecked" for the rare one an IRC checked), and leave them out of the energy profiles (the reaction page's path, the job's IRC entries) and so out of the kinetics; an edge with a real step keeps it. What the explorer stores is unchanged.

- **Explorer: a subsystem TS or IRC that lands in a spectator's room is redone on the whole box.** Since the cut (3d972d5), a fast TS (and a channel pair's) is searched on the reacting molecules alone and put back among the spectators by one rigid motion, and so is its IRC. The subsystem can change shape so much on the way (1.5-2.7 Å RMSD from either start state) that it overlaps a spectator. In sb-t24's 40 cut-arm runs, 26 of 1342 TSs with spectators were put back with a subsystem atom closer than 0.75 x the covalent radii sum to a spectator atom, and 37 of 1051 IRCs had such an end. The start states never come closer than 1.26. Those IRC ends were minimized on the whole box and filed as 38 species that no proposal made, e.g. C=C(C)C1CC1=O.C=COC in isoprene + methyl acrylate. Re-minimized here, ends put back closer than 1.0 bonded across the cut in 28 of 65 IRCs (4 of 200 sampled at 1.25 or more). The TS's energy, its subsystem's plus env, then sits on another reference than those ends: the one verified negative barrier of sb-t24 (isoprene_ma r3 ch_0_9_4, whole TS +702 kcal/mol over its stored energy). None of these steps reached a populated species or the final kinetics. 22 of the 26 clashing TSs are closer to the end state than to the start (RMSD), but are placed in the start's frame. Placing them otherwise was weighed and not taken. A rigid fit onto the start state among its spectators still leaves 21 of 26 closer than 1.0. Fitted into whichever state is closer, among that state's spectators and with its env, 3 still clash and 7 are more than 20 kcal/mol off their whole energy, and it would move the energy of every cut TS nearer its end state (30 of a sample of 60). `Subsystem.clashes` now tells a put-back with a subsystem atom closer than the sum of covalent radii (1.0) to a spectator atom. A fast TS that clashes is searched again on the whole box, as before the cut, and keeps no ends file, so its IRC check runs on the whole box too. An IRC whose put-back end clashes is followed again on the whole box. In sb-t24 that would have been 43 of the 1342 fast TSs with spectators (3.2 %) and 30 more IRCs, in 19 of the 40 runs (f0007, isoprene + methyl acrylate, furan + maleimide, methyl formate, cp_mbl). One step of the final kinetics was among them (methyl formate r3, a channel rotamer whose IRC end was put back at 0.999). Replayed from their start states with this change, 36 of those 43 fast TSs are found. Of the 35 that a forced whole-box search also finds, 32 are its TS (they fell back, and their IRCs ran whole), and 3 now keep clear on the subsystem. Searches without spectators are unchanged.

- **Explorer: a negative barrier on a step no IRC has checked says what it is.** In scoreboard batch sb-t24 (60 runs, about 23,750 steps with a TS), 281 steps had a TS below one or both of their species, and 280 of them had no IRC. They are TSs of the fast-TS jobs: one TS optimization from the peak of a geodesic path between two species, or between a conformer pair of their channel sampling. It ends on some first-order saddle and is filed under the pair it started from until an IRC checks it. In 279 of the 281 the TS lies below one of the two structures its own search started from. IRCs of them at the run's level (g-xTB, axtb) never join the two species. In 152 both ends are one species (a bond rotation of another species, or of an end), in 105 they are another pair, and 24 IRCs fail. All the energies are at one level: the species and whole-box TS energies, recomputed, match to 0.0 kcal/mol. The warning blamed unminimized ends, mixed levels or a sparse path. For an unchecked step it now says that the TS is the saddle of some other motion, takes no part in the final kinetics, and is filed under its real species by its IRC, or dropped, if the kinetics need it. The warning for checked steps is unchanged, and the explorer's behaviour is unchanged (text only). Such TSs are not rejected when they are found: 58 steps of the final kinetics in sb-t24 (methyl formate, cb_diester, isoprene) began as a TS below an end of the pair asked for, and their IRC filed them under the pair they join.

- **Nanoreactor on a QM/MM system: the link hydrogens stay in place with every force (Piston, Collide).** Since the Nanoreactor's forces run on the reactor and collide generators, an expansion of a QM/MM system passed its anchors (the link H and the QM atoms they cap, in the QM model) only to the older xtb nanoreactor. The reactor and collide held nothing, so the residues' ends drifted off in the hot MD, and Collide could pull a link H. They now get the anchors too and hold them as the older nanoreactor did: every pair of anchors at its starting distance, harmonic, xtb's `$constrain` force constant 0.5 Eh/bohr² (E = k (r - r0)²). The restraint acts in every MD step (pulls, free runs, piston) and in the quench of each product. Collide never pulls or pushes an anchor. It never turns a molecule that holds one either. Two capped methanols and a water at 2200 K with the piston and pulls: anchor distances stay within 0.17 Å of the start, against 4.7 Å without anchors. A run without anchors (anything but QM/MM) is unchanged: the same random draws, pulls and products.

- **Explorer: a reaction's TS is searched on the molecules it takes part in, not on the whole box.** Since the Nanoreactor tool was merged into the expansion (0e122f8), every proposal of a box of molecules (the reactor's, a seed of several molecules) was searched whole: its path search, TS, IRC, their Hessians and steering single points ran on every atom in the box ("whatever is being given to TS opts is the entire Reactor MD system"). Before each search between two whole states the explorer now takes their subsystem (`network_expansion.subsystem`): the molecules -- connected pieces of the two ends' bond graphs together -- that hold an atom whose bonds change, so a molecule that relays an atom (a water shuttling a proton) is in it and a bystander is not. This is the reacting complex the free energies already counted (`free_energy.ts_groups`). The fast TS, path-search pieces and their TSs, IRC checks, TS rotamers and channel sampling (its conformers too; they no longer set a species' reference conformer, being the subsystem's) run on it, and a spectator's rotamers are no longer TS guesses; the TS, its IRC and the pieces' ends are put back among the other molecules where they are, so each step joins the same whole-state species as before. A TS's energy is its subsystem's plus what the rest of the box adds at the reactant (E(reactant) - E_subsystem(reactant)), so its electronic barrier is the subsystem's own; its free energy counts the spectators apart (each its own molecule: its energy and Hessian), as the species' free energies do, with no calculation on the whole box. A TS with spectators is no longer also counted "bound" (the whole complex as one molecule, the lower of the two kept): that took a Hessian of the whole box at a geometry that is now no saddle of it. When every molecule takes part (a one-molecule seed, a bimolecular reaction of two molecules) nothing changes: formic acid alone and formic acid + water's hydration give the same species, TSs and kinetics to the last digit (tests/test_subsystem.py). QM/MM systems and profiles with restraints are searched whole, as before. Still whole: `--connect-mode full`/`--steer flux` (the recursive connector), `--connect` path searches, and `refine-energies --mode reoptimize`.

- **Web: one Nanoreactor in place of Reactor MD and Collision MD.** A network expansion's Grow stage and the Reacting mixture offer one MD choice, the Nanoreactor, with its forces switched on and off: Piston (the wall squeezes in and out), Collide (springs pull pairs together), or both. It sends `--generator nanoreactor --generator-option forces=...`. Piston and Collide together run what Reactor MD ran, and Collide alone what Collision MD ran. Remembered forms and Run again of older jobs open on the Nanoreactor with those forces. The Reactor view names the forces and draws each pull, as a spring between the two atoms and a band on the timeline, from the run's `schedule.json`. Expansions with Collide now show the Reactor view too.
  The standalone Nanoreactor tool is merged into it: the network expansion grows by the Nanoreactor by default, several molecules go to the Reacting mixture, and the old tool is no longer offered (its operation stays for older jobs, Run longer and the interactive Reactor's Stop & analyze).

- **Web: the g-xTB backend defaults to automatic (axtb).** The g-xTB settings' Backend leaves the choice to the engine (axtb, or the g-xTB program for what axtb can't run) unless a profile names one. Same level of theory either way.

- **Web: g-xTB's optimizers are shown and can be chosen.** The g-xTB settings have a TS optimizer (qcopt, the default, or Sella; it also follows the IRCs) and a Minimizer (qcopt, Sella, geomeTRIC, L-BFGS or the g-xTB program's own, which the form flags with axtb). Their defaults come from the engine. Neither changes a profile's level of theory, so results with either optimizer stay comparable. The help text no longer says g-xTB's TS searches, IRCs and minimizations run on Sella: since qcopt became the default (PR #43), they ran on qcopt. Other ASE engines still use Sella.
- **Explorer: the mirror-image check no longer hashes every species' geometry once per chiral species.** `MirrorFinder.species_mirrors` compared each species' mirror image with the others by graph hash, recomputing every species' hash (a sha1 of its whole geometry) each time: N^2 hashes per kinetics refresh. With 380 species (a `--known` follow-up of F0007) that was 309 of the main process's 618 s (cProfile, 12 workers), so the queue waited on it; the hashes are now made once per call.

- **Saved steering single points are reused whatever the thread or process counts.** Their level label included the engine's `n_parallel`/`n_threads`, so a rerun with other `--workers` (or another machine) computed every one again.
- **Channels: when only one end is chiral, the pairs cover both approaches.** A sampling of isoprene + methyl acrylate's meta or para adduct searched pairs of seed-complex conformers with that one enantiomer of the adduct. The start pool never held a conformer's mirror image, so it never held the pair (R*, P): the mirror image of (R, P*), the pair with the adduct's other enantiomer. One sampling therefore gave one approach, endo or exo, decided by the enantiomer. Seven of 15 isoprene runs (sb-t18) missed meta exo and three missed para exo, and their para:meta came out at 2.03 or 0.83 instead of the full search's 1.26. When one end is an achiral molecule and the other is not, the achiral end's pool now also holds each conformer's mirror image (same energy) and is not merged. The pairs with a mirror image get their own `pairs_per_mechanism` quota, since their endpoint RMSDs run higher. In a local check, one sampling of r0's meta adduct gave M3 (endo) and M2/M4 (exo), and one of r7's para adduct gave P1/P3 (endo) and P4 (exo). Each sampling now searches twice as many pairs per mechanism (9 to 18) and takes 85 s instead of 30. Pools where both ends or neither are achiral are unchanged.

- **Explorer (async): a run no longer crashes when its last job adds a step.** Formic acid run r4 of scoreboard batch sb-t14 (develop 544cb14) stopped after 85 s with "Network expansion failed: TypeError: 'NoneType' object is not iterable". The queue's last job, a single TS between two dihydroxycarbene conformers, added a step. Its kinetics refresh was held back (it runs at most once in three times as long as the last refresh took), so it ran only when the queue drained, and it then queued that step's TS single point at the steering level. The drain hook reported that it had queued nothing, so the queue tried to ice the single point's job as if it were a path-search piece: `list(None)` of its missing pair. The hook now counts the steering single points its kinetics queued, and the queue runs them before it ends.

- **Explorer (async): a species first found at the IRC end of a rotamer TS is paired with the species the search started from.** In isoprene + methyl acrylate run r3 (sb-t14, both arms) and run r10 (develop 544cb14), para:meta came out at 2.5-2.8e8, 15 kcal/mol off. No proposal made the meta adduct. It turned up only at the IRC end of a rotamer of the seed's hetero-Diels-Alder TS (that adduct's [3,3] shift to meta, 30.1 kcal/mol above the seed). The rule that pairs a new IRC-end species with the species its search started from needs the step's asked pair, and rotamer steps had none. So the seed was never paired with meta, and meta's only route stayed the stepwise one (kinetics barrier 49.9 kcal/mol from the seed against 34.6 for the concerted M1). A rotamer's step now records its parent's pair. A rotamer whose IRC goes elsewhere still asks for no path search: its parent's step already has its TS. In r10, the queue's single TS for that pair is M1 itself (23.18 kcal/mol, concerted, IRC seed to meta; checked locally). In r3 it is not enough: there the pair's single TS, its path search and (locally) its channel sampling found no concerted meta TS.

- **Channels: a mechanism's path searches start from the right face.** Each mechanism kept the `pairs_per_mechanism` conformer pairs with the lowest endpoint RMSD, which does not see on which side of an atom a forming bond's partner waits. Isoprene + methyl acrylate's R para adduct got all its searches from complexes with the acrylate's other face to the diene: a concerted TS in 1 of 29 such searches over 30 explorer runs (mostly an ene TS 20 kcal/mol higher), against 30 of 46 from the right face, and in 2 of 15 seeds no concerted para TS at all. A pair whose start holds a forming partner on the other side of an atom the product makes a stereocentre (four neighbours of four kinds, by graph symmetry) now ranks after every right-face pair of its mechanism; RMSD orders the rest as before.

- **g-xTB from axtb: SCF accuracy 0.01 by default, so tight minimizations converge.** The axtb backend ran the SCF at the program's default accuracy (1.0), where the gradient can be off by ~1e-4 Eh/bohr on structures far from equilibrium: five times the 1e-3 eV/Angstrom (1.9e-5 Eh/bohr) a minimization asks for. qcopt then crept on for 3000 steps of 6e-8 bohr without reaching it (35 of 31k IRC ends in scoreboard sb-t11, 29 of them methyl formate, each failing its IRC check; every step was a fresh axtb calculation, nothing stale). At 0.01 the gradient matches finite differences to ~1e-6 and the three methyl formate ends that stalled converge in 10-15 steps; an SCF takes ~4 more iterations (9 -> 13). `--acc` in `extra_args` still sets it. The program backend is unchanged.

- **Web: an expansion's steps left without an IRC check are drawn unconfirmed.** A run that ends on its time budget now leaves its unchecked steps out of its final kinetics (summary.json: `files.verified` false, `left_out_of_final_kinetics`). The live network's final picture drew them like any other step; it now draws them dotted, says why on hover and in the legend, and where a pair has a checked step shows that one even when an unchecked one is lower. (The workspace already kept them out of Kinetics as unverified.)

- **Web: a real Reacting mixture reads right.** The first real run (formic acid, 1500 K) showed its feed as the snapshot file's path, every chiral-TS step twice (mixture.json lists it again as its mirror image, a second saddle of equal energy that the kinetics count), a two-form species ("A|B", the dihydroxycarbene's cis and trans) as a broken picture, and a 1e-9 share as "1e-7%". The page now names the feed as in the workspace, draws a step and its mirror image as one reaction marked ×2 with both channels' conversion, draws the first form, and writes "<0.01%".

- **Explorer (async): a run that ran out of time ends on kinetics of IRC-checked steps only.** Out of time (time budget, stop, species cap), the end-of-run IRC checks are skipped, and steps whose single TS no IRC had checked yet stayed in the final kinetics: in an F0007 run all the final product went through one such step, a conformer change's saddle 4.4 kcal/mol below the seed, and in 6 of 160 scoreboard runs one or two unchecked steps carried 98-100 % of the final amounts. Those steps now stay in the network and summary as steps, marked `left_out_of_final_kinetics` with the reason, but carry no rate in the final kinetics (summary.json `kinetics_barrier_kcal` null), and so do the steps only they reached from the seed; the kinetics' basis says how many. Live kinetics, exploration and runs that end within their budget are unchanged. Re-scored with them left out (the 160 runs and the F0007 one), no channel loses its connection, the scored selectivities move by at most 0.07 kcal/mol (acetic acid's error in one run from 2.46 to 2.43), and the final amounts move by 98-100 % in those 7 runs, <= 8 % in the rest.

- **Explorer (async): the seed's reactor products arrive together, after all its batches (~400 s).** Streaming them batch by batch cut what the seed's own products got: its first batch alone (12-18 distinct products from the seed in isoprene + methyl acrylate, the rest of its 50 states reached only through other products) filled the 50-product cap, and its next batch waited behind the TS searches (rank 3, every worker), in isoprene for the whole 30 minutes. Run as one job, as before, its four batches find 42-57 products of the seed and the Diels-Alder adducts are proposed in 9 of 10 seed runs (para 5/5, meta 4/5) instead of 3 of 10 (scoreboard sb-iso 431142d vs sb-dev6 4076e41, same seeds). The seed's TS searches now start after its reactor (~400 s instead of ~190 s); later species' batches still stream.

- **Web: the Landscape shows side products with their real shares.** Routes under 1 % of the main flow were left out and shares rounded to whole percent, so a run with a 0.04 % side product read as "100 %" with nothing beside it. The next few side routes are now drawn faint with their shares as they are (0.04 %, <0.01 %), and the main one reads ">99 %".

- **Web: the Landscape follows Kinetics.** It used to draw the last Kinetics run and stay there: a mixture or temperature changed in the Kinetics form without Run, or a network growing (steps found, moved to their real pair, checked), left it showing an older answer with no sign. Now both views share one run, and the Landscape runs the kinetics again by itself when Kinetics' current settings or the network differ from what it drew (at most every 10 s while a run grows the network), the old diagram greyed meanwhile; its footer names the starting mixture.

- **A running expansion's step whose IRC joins other species goes to them.** The explorer reports a step under the pair it searched before its IRC is checked; when the IRC's ends (read by molecular graph) are other species, the step leaves that pair's edge, saying where its IRC runs, and joins the edge of the two species it does connect (barriers from its TS's energy) once the run has both. Before, it stayed on the searched edge as unverified: the Wittig run's "ylide + acetone -> phosphine oxide + isobutylene" carried the oxaphosphetane's ring-opening TS (1.1 kcal/mol), the reaction page played that, and kinetics including unverified barriers used it.

- **Explorer (async): a generator's proposal job reserves no more workers than it runs.** With `n_seeds` set, the reactor runs that many trajectories at a time, but its job held `parallel` (= `--workers`) slots: 4 MD runs with 10 workers showed 10/10 busy and kept the other 6 from anything else.

### Changed
- **Web: the live network is mostly the network, grown from the start.** One bar holds the run's name, clock, size, the reactor's MD and *How computed*; the network fills the rest of the screen. Instead of a column per reaction from the start, with piles of dots above, the start sits in the middle and every species found sits beside the one it was found from, tied to it by a thread, packed into the stage's shape. A species gets its structure where it stands once it holds material or lies on a route to a product, and keeps it, faded, when it no longer does. The layout grows frame by frame and keeps each place with the time it was taken, so a replay shows every moment as the run had it, scrubbed either way, and early frames fill the stage too. What forms sits beside the network at a fixed size, with *Molecules / Mixtures*; hovering a row picks out its structure. On the glycine run at 1440×900, structures, dots and rows cover 45 % of the stage at the end (23 % with columns) and 32 to 51 % during a replay (11 to 27 %); the page holds about 750 characters (2,360 before this rework) and no longer scrolls. The method note, the key, the work done and the reactor's products open on demand; the electronic-energies warning is a chip, *Electronic energies*, and one line in the note (a frequency calculation failed, or is not done yet). The strip's copy of the leading products (and its sparkline) is gone. The landing's Network picture shows this view.
- **Web: the reactor's events (the ghosts) are drawn at a fixed size on screen whatever the zoom (about 90 px across, 115 px with their ring), five at a time, inside the view and never stacked, and a replay plays them.** A replay used to step from frame to frame and look only 10 s back, so it never showed one (on the glycine run none of the 1,237 events fell in that window); it now plays the events its clock passes. A finished run opened at its end no longer marks every structure as new, the electronic-energies chip waits for the first step (before it nothing runs on either energy), and a benchmark's selectivity gauge no longer runs into the title of what forms.
- **Web: the landing shows the three scales mepd works at: a molecule, a path, a network.** It led with growing a network, so a visitor who wanted transition states could take mepd for a network tool. Under the title "Minimum Energy Path Dynamics (MEPD)" is one row, small to large, each a picture of a real run's own page (a click opens it), one line and one action: Molecule (the SN2 TS page's 3D view in Orbitals › Fragments, chloride's HOMO meeting bromomethane's σ* LUMO, overlap 0.16; its *Open* turns that view on; *Draw a molecule*), Path (the same page's diagram, where the first path search's frontside TS at 53.2 kcal/mol sits beside the backside one sampled after it at 8.6; a reaction SMILES box starts Reaction channels on that reaction) and Network (glycine; a molecule box grows its network, hot as before). Method details moved into hover text. The SN2 example's tag gives the barrier its TS page shows (8.6, from the lowest reactant geometry either search found; the channels run alone measures the same TS from its own, 0.7 kcal/mol higher, and reads 7.9). An example's *Open* lands on the calculation it shows and opens the copy made before when that still has it (`POST /api/examples/{slug}/open` takes `reuse` and `job`; `showcase_tool.existing_copy`), so clicking around no longer uses up the demo's sessions. `showcase_tool.pack` leaves out an Orbitals run's orbital cubes (rebuilt on demand).
- **Image: axtb pinned to v0.1.2 (675f523), the last commit deployed.** CI followed axtb's `main`, which is now the 0.2.0 release (65d0f64), built for the final qc* releases; on mepd's pre-port locks the image's check reported axtb missing and the build failed (run 44644328039; nothing was deployed), and linus's axtb-d4 patch went unused. The workflow's `axtb_pin` and the Dockerfile's `AXTB_COMMIT` default now name v0.1.2, as `linus_pin` does for linus. Unpin when mepd takes the new qc* stack.
- **Image: linus is read from `atomsforhumanity/linus-develop`.** linus's private development repository was renamed from `atomsforhumanity/linus` (2026-11-19), and that name now goes to linus's public release repository, which holds only release cuts. The CI workflow's `git ls-remote` (deploy key and token paths), the Dockerfile's `LINUS_REPO` and token clone, and the deploy READMEs now name `linus-develop`, so builds keep following linus `main` (still pinned to e464f5d) and don't clone the public cut. The deploy key and token moved with the repository; no secret changes.

- **Deploy: the beta runs on afh-c03.** afh-c04 was drained on 2026-11-16 for a hardware check, and the data (`/nvme1/mepd`) was copied to afh-c03 and checked file by file; `mepd-demo.yaml`'s `nodeSelector` now names afh-c03, so a deploy no longer puts the pod back on afh-c04, where it would wait unscheduled. `deploy/k8s/README.md` says how to move to another node.

- **Web Path map (channels): read as mechanisms, with an energy profile.** With intermediates the map got hard to read: a split path and its sub-paths drawn over each other, the intermediates unmarked, a blotchy surface under every line, one colour per conformer pair ("pair 0 6 · branch-0") and four paragraphs of text above. Now each pair's search is one route from reactant to product through its elementary steps, chained end to start (the easiest way when there are several), its minima named by bonding pattern (R, I1, I2, ..., P; the same intermediate keeps its name in every pair), and pairs through the same minima in the same order are one mechanism: one colour and a letter, A the lowest highest point. The map draws the routes with their minima and optimized TSs; under it, "Energy along each route" puts every route's steps side by side, so their minima line up and barriers compare step by step. A list of mechanisms (sequence, highest point, steps, pairs) opens into its pairs and their steps (highest point and rise per step), and a step into the 3D image viewer; hover and selection are shared by the map, the profile and the list. The chains the search split ("Search history") and the fitted energy surface are toggles, off by default; the explanation is behind "?". Colours are a fixed categorical order checked for colour-blind separation, light and dark. `mepd/web/channels_pes.py` (`_routes`, the map's `routes`); `tests/test_channels_map.py`.

- **Web: the Map finds routes between any two molecules.** It only offered the easiest way in from the network's start to the molecule open, and choosing both ends was not possible. **Route A → B** opens a from/to bar: each end is filled by tapping a molecule on the map or typing its name. Once the start is chosen, molecules no searched route reaches fade. A neighbourhood offers Route from here / to here, and two selected molecules offer Routes between them. Up to eight different routes are listed (Yen's method over the searched steps, backward where the reverse barrier is known), the lowest highest barrier first, then the next highest, then the fewest steps, and the chosen one is drawn as a strip. Also fixed: molecules that were hidden when a new strip or neighbourhood was laid out kept an earlier layout's animation and ended up in the wrong place.
- **Web: Network expansion on several selected molecules grows one network from all of them together.** It used to start one expansion per molecule, each alone, so they could never react with each other (the card said to build a complex first). Now one run starts from their complex: the one already in Explore with exactly those molecules if there is one (e.g. docked), else the molecules packed side by side (`mepd.complexes.packed`), added to Explore as the seed node; the explorer minimizes its seed first. Its spin is the lowest (two radicals start as a singlet). A preview (Show command) adds nothing. Hessian sampling and basin hopping still run once per structure: they displace the seed as given, and a packed complex is not a minimum. A transition state among the selection is refused.
- **Web: the live network says what forms per molecule, not per box state.** A species is a whole box (every molecule of the start, reacted or not); the outcome lane now shows the five leading molecules, each with how much forms per starting box at the end of the simulated time, counted over every state that holds it ("per methyl formate: CO 0.99, methanol 0.92, formaldehyde 0.08, H2 0.07"; "per starting pair" for two starting molecules; never a percentage, since 2 H2 in a box count twice), and the strip the top three and what is left of each starting molecule. Molecules are told apart by the stereo of each species' geometry (the explorer's SMILES carry none, so endo and exo adducts read the same); a molecule and its mirror image are one when the run counts mirror images, as its kinetics do. A toggle shows the outcomes as whole mixtures (the box's states, as shares of the starting boxes); the Table view lists both; a Reacting mixture reads in mol per mol of feed. The columns say in plain words how many species are how many reactions from the start.
- **Web: the live network is a growing reaction scheme** (a network expansion's page and a Reacting mixture's). Left to right by steps from the start: a species gets a cell with its structure once it holds 2 % of the largest amount, lifting out of its column's pile of what was explored (one dot per species found), and routes read left to right, start to product. An outcome lane at the right holds the three leading products with their amounts as a share of the start (and a benchmark's selectivity, validation only). A strip on top says the run time against the budget, what the explorer does now in words, the counts, the leading products and how long the answer has held, the steering level, and opens the Reactor MD. Steps are coloured by their half-life at the run's temperature against the simulated time (the fixed 10/20 kcal/mol bands made every step red at 1500 K, and failed colour-blind checks), routes in their product's colour. Arrivals grow from where they were found, searches march between their two species, and the reactor's reaction events show as faint ghosts of their movies (click one for the full movie), caught by a species only when that is verifiably what the event made (its products at its own MD frames are that species' molecules, compared as the network compares species); none of it moves under reduced motion. Nothing placed moves except to keep a route reading left to right, so a replay and the live run look alike (the old page laid everything out again every 4 s). A Table view lists every species; the Look closer doors, the reactor's products and the corrections are below. Polls ask only for the frames they lack (`?since=`).
- **Web: hover cards in the live views are always fully visible.** A species', step's or reaction's card sits beside it on the side with the most room, never over it, inside the page; it stays open while hovered, focus opens it, Escape closes it, a tap pins it.

- **Path searches do less needless work (same gradients, same results; found by team42, 9-12 % of a path search's wall on its 24 development reactions).** A structure's bond graph is built when first read, not at every construction and coordinate update (1,200-2,900 OpenBabel perceptions per path, most never read; a QM/MM subset graph is still built at once). NEB projects each chain once per step instead of three times, and drops the deferred graphs of its history without building them. FNEB reuses a pair's geodesic distance (FSM-TS shares it).
- **Web Path map (channels): read as mechanisms, with an energy profile.** With intermediates the map got hard to read: a split path and its sub-paths drawn over each other, the intermediates unmarked, a blotchy surface under every line, one colour per conformer pair ("pair 0 6 · branch-0") and four paragraphs of text above. Now each pair's search is one route from reactant to product through its elementary steps, chained end to start (the easiest way when there are several), its minima named by bonding pattern (R, I1, I2, ..., P; the same intermediate keeps its name in every pair), and pairs through the same minima in the same order are one mechanism: one colour and a letter, A the lowest highest point. The map draws the routes with their minima and optimized TSs; under it, "Energy along each route" puts every route's steps side by side, so their minima line up and barriers compare step by step. A list of mechanisms (sequence, highest point, steps, pairs) opens into its pairs and their steps (highest point and rise per step), and a step into the 3D image viewer; hover and selection are shared by the map, the profile and the list. The chains the search split ("Search history") and the fitted energy surface are toggles, off by default; the explanation is behind "?". Colours are a fixed categorical order checked for colour-blind separation, light and dark. `mepd/web/channels_pes.py` (`_routes`, the map's `routes`); `tests/test_channels_map.py`.

- **Web: the Map finds routes between any two molecules.** It only offered the easiest way in from the network's start to the molecule open, and choosing both ends was not possible. **Route A → B** opens a from/to bar: each end is filled by tapping a molecule on the map or typing its name. Once the start is chosen, molecules no searched route reaches fade. A neighbourhood offers Route from here / to here, and two selected molecules offer Routes between them. Up to eight different routes are listed (Yen's method over the searched steps, backward where the reverse barrier is known), the lowest highest barrier first, then the next highest, then the fewest steps, and the chosen one is drawn as a strip. Also fixed: molecules that were hidden when a new strip or neighbourhood was laid out kept an earlier layout's animation and ended up in the wrong place.
- **g-xTB in implicit solvent runs in one in-process axtb call, with analytic Hessians (mepd#40).** A profile's `[solvation]` table on g-xTB with the axtb backend (the default when axtb is installed) now computes the composite E_gxtb + [E_GFN2+ALPB/GBSA - E_GFN2] in axtb (`GXTBCalculator.axtb_solvation`), instead of wrapping the engine in `SolvatedEngine`, which ran two xtb GFN2 processes per gradient and differentiated the composite numerically (6N gradients of three programs) for Hessians. axtb runs mepd's retry ladders for both parts and the zero-dG_solv check, logs a structure that converged only on a retry rung, and keeps the g-xTB engine's own optimizers (qcopt by default; before, solvated g-xTB always went through ASE and Sella). Checked against the program route (water, acetate, caffeine; water, hexane, DMSO, THF, methanol, toluene; ALPB and GBSA): energies within 1.2e-8 Eh, gradients within 8e-6 Eh/bohr; at the programs' SCF accuracy and conventions (`axtb_conventions = "gxtb"`, `--acc 1.0`) within 2e-11 Eh and 8e-11 Eh/bohr, so the remaining gradient difference is the program route's looser GFN2 SCF (xtb's default accuracy; axtb runs all three parts at mepd's 0.01). The analytic composite Hessian matches central differences of the composite gradient to 2.4e-5 Eh/bohr^2. HCN -> HNC in water: the same TS energy (to 1e-8 Eh) and barriers (48.31 / 41.42 kcal/mol), TS + IRC + frequencies in 1.5 s against 5.8 s. One energy and gradient (one thread, fresh geometries): water 0.4-0.8 ms against 22-45 ms, caffeine 19-29 ms against 68-71 ms (the program route's g-xTB already ran in axtb). The GFN2 halves follow `axtb_conventions`: in axtb's default conventions an SCF that fails with Broyden mixing tries DIIS before Fermi smearing, so stretched structures stay on the 300 K surface more often (Colton's stretched HF: 300 K instead of xtb's 5000 K rung, dG_solv 18 kcal/mol apart there); on ordinary molecules the conventions differ by <= 5e-7 Eh. `axtb_conventions = "gxtb"` reproduces the three programs rung for rung. The GFN2-xTB correction for other engines (MLIPs, ASE calculators, `mepd solvent`'s single points) runs its pair in axtb too (`SolvationCorrection.backend`), with the same ladder. CPCM-X, `[solvation] backend = "xtb"` or an `executable` keep the xtb program. `mepd solvent` still labels the composite as a correction, not a native model. Both need axtb's 0.1.0 release (`axtb_backend.supports("composite")`, probed once): with an older build, such as the image's former pin 59cc1a4, which has neither the composite nor GFN-FF, mepd uses the xtb program as before.

- **The GFN-FF environment of QM/MM runs in axtb, in this process (mepd#41).** `GFNFFEngine` (the default low level, `mm = "gfnff"`) computes GFN-FF with axtb when it is installed: a term-by-term port of xtb's GFN-FF, run in xtb 6.7.1's conventions (the force field mepd ran through xtb, in the image and the g-xTB build), the topology set up once per reference geometry and kept, as the cached `gfnff_topo` did, one calculator per thread and topology. No xtb process, input file or topology file per call (a 1029-atom water box's `gfnff_topo` is 72 MB, copied into every call's directory), and none of xtb's memory ceiling: xtb allocates an N_AB^2 x N_H array over the hydrogen-bond atoms in every evaluation (grimme-lab/xtb#1515), 10 GiB for 1000 waters and out of memory at 1700. Here 1728 waters (5184 atoms) take 13 s and 0.8 GB on one thread. Against xtb 6.7.1 (acetate in 94 waters, 343 waters, a kept topology and a fresh one): energies within 1.8e-8 Eh, gradients within 1.4e-9 Eh/bohr (xtb reads Angstrom from a file with CODATA 2018's bohr, mepd passes bohr with 2022's), 2.5-6 times faster per call. Its Hessian is analytic. `memory_gb` and the region check's size warning follow the backend (warned above 6000 atoms in axtb, 1500 with xtb). `[qmmm] gfnff_backend = "xtb"` or `MEPD_GFNFF_BACKEND=xtb` runs the program. GFN1/GFN2 low levels, xtb dynamics (the mean-force sampler) and `XTBEngine` still run xtb, and so does GFN-FF with an axtb older than 0.1.0 (`axtb_backend.supports("gfnff")`).

- **g-xTB runs on axtb by default.** A g-xTB engine whose profile names no `backend` now computes with axtb, AFH's in-process Rust g-xTB 2.0.1, at SCF accuracy 0.01. It gives the program's energies, needs no program start per call and has analytic Hessians. Settings axtb can't serve fall back to the g-xTB program, with no error: GFN-xTB (`add_gxtb_flag = false`), `minimizer = "xtb"`, an `extra_args` option other than `--etemp`/`--acc`/`--iterations`, an explicit `executable`, or no axtb installed. A profile that names a backend keeps it. The level of theory and the cache keys are unchanged, so earlier results stay at the same level. The benchmarks already ran with `backend = "axtb"`, and an engine built without that line is field-for-field the same.
- **axtb is a dependency of the `gxtb` and `discovery` extras** (axtb 0.1.0, on PyPI as a wheel for Linux x86_64,
  Python 3.10+). `backend = "axtb"` and the proposal MD (reactor, collide) used it but nothing installed it.
- **`mepd discovery expand --max-species` defaults to 400 (was 200).** On the scoreboard (8 systems x 5 replicates, runs sb-mc5 and sb-cap400) 11 of 40 runs at 200 stopped early at the cap and none at 400; recall was equal or better (cp_mbl full recall 4/5 -> 5/5). The cost: methyl formate's median settle time rose from 593 s to 1206 s (15 replicates each, sb-mf15; Mann-Whitney p = 0.051), within 30 min in all 15 runs. The web's expansions take the CLI's default.
- **Web: follow-up network expansions hand earlier runs to the explorer as known (`--known`).** An expansion passes the output folders of the workspace's finished or stopped expansions at the same level of theory, so the explorer can take their species, verified steps, steering single points and Hessians as known instead of redoing them ("Reuse earlier expansions", on by default under Run). Only once the installed `mepd discovery expand` has `--known` (the explorer team's change, in progress); until then nothing changes. The live network marks species reused from an earlier run (↺).

- **Kinetics from an expansion's own start just works.** A network expansion queues one minimization job (per charge and spin) for the molecules of its mixtures that have no energy at its level -- its start's too, e.g. acetone and an ylide it was run on together -- as they appear: kinetics counts a reaction from its molecules apart, and the run optimizes each mixture whole. The Kinetics page now says first when the starting mixture is not in the model and why (no energy yet: **Compute them**), and when steps of a running expansion are left out until their IRC check (**Include them now**).
- **Web: the network expansion's steering cards say what they do.** "Material flow, within reach" (the default: the live kinetics' flux threshold, and only species some route reaches under the barrier cutoff), "Material flow, no cutoff" (the older rounds-only mode, a full path search per reaction) and "Energy window"; the manual and "?" entries say the same.

- **Web: network expansion in four stages, each chosen on its own.** The card's fixed presets (Bond rules, CREST msreact, "Reactor, live", Nanoreactor) are gone: **Grow** (bond enumeration, CREST msreact, collision MD, Reactor MD, the nanoreactor on QM/MM), **Connect** (Fast, path search, no TSs, plus channel sampling), **Steer** (within reach, where material flows, energy window) and **Run** (live queue or rounds) are chosen as cards, with the combinations the explorer cannot run greyed out with the reason; a stage moves to the nearest allowed choice when another rules it out, and says so. The grower is always named on the command line (the CLI's 'auto' picked an MD generator under access steering, so "Bond rules" with access steering ran collisions). A manual page (/manual/network-expansion) and the "?" entries explain each choice.
- **Explorer (async): the reactor's products join the network after every MD batch.** Each batch's products are minimized and their pairs queued for TS searches at once, while the species' next batch runs; batches, seeds and the convergence rule are unchanged (`reactor_generator.reactor_batch`, a generator's optional `propose_batch`). Before, nothing grew until all of a species' batches had converged. A species interrupted mid-batches restarts its batches on resume.

- **Web: a reaction page goes back where it was opened from.** Its breadcrumb names that page (Landscape, Kinetics, Reactions, a live network, Explore) and returns there, as does Esc (now at once: the page's own selection no longer takes a first press); the page's address keeps it (`?from=`), so reload and Back do too. Back on the Landscape, the route opened last is marked.

- **Network expansions: only steps whose IRC joins their two species count; the reaction page plays the step you opened; species no Lewis structure fits are drawn.**
  - A running expansion reports each TS under the pair it searched, before its IRC is checked; the check then moves it to the species its IRC really joins, or drops it (e.g. a search that slid into acetaldehyde's methyl rotation, a "TS" ~100 kcal/mol below the species it was reported between: the negative barriers). The web took those reports as they came. Now a live step is unverified (kinetics leaves it out by default) until its IRC's ends read as its two species (by molecular graph, `mepd/web/step_check.py`); the finished or stopped run's summary settles every edge: its real steps on their real pairs, and an edge that held a dropped or moved step back to proposed, saying why. Workspaces from before are set right when opened.
  - Each species' final, lowest structure from the run becomes a conformer of its node (the barrier floor), so no TS sits below the species it starts from.
  - A path's highest point (no TS found) reads as an upper bound on the reaction page.
  - The reaction page plays the very step on that edge (its own IRC, `GET /api/edges/<id>/step-path`, energies from its start's node), not the run's lowest path. Opened from the Landscape, it reads the route's direction and shows the kinetics' barrier beside the path's.
  - The live network shows a finished run's real steps only, and species no Lewis structure fits (ylides, hypervalent atoms: the reactor's "unusual bonding") drawn from their geometry with their formula (`mepd/web/depict_graph.py`). While the reactor's MD runs, "Reactor found so far" draws its products from the frames they formed in.

- **Network expansions count in kinetics.** After an expansion (finished, or stopped with Stop & analyze), Kinetics said no reaction had a barrier.
  - An expansion's steps now keep their TS's own energy on their edges (kinetics measures every barrier from it), from the live step events and from the finished summary. Workspaces from before get it back when opened: from the summary, and for the steps a stopped run's summary leaves out, from the run's step events.
  - The expansion's own optimized seed gives the seed's node its energy at the run's level (one more conformer). A seed that came in without one (a reactor's molecule, a drawing) dropped out of kinetics, and with it everything it starts.
  - Reactions to separated molecules (an expansion optimizes each product mixture as a whole) need each molecule's energy: Kinetics now names the molecules missing one and offers **Compute them** (one minimization per charge and multiplicity, seconds with g-xTB), then **Run kinetics again**.
  - A startup backfill no longer overwrites a known TS energy with "not found".

- **Web: the live network's steps say what they are, and its key reads in words.**
  - Steps end at the cards with an arrow the way material flows. The routes that carry material are drawn strong, with their barrier on them ("‡ 28.6"); steps that carry next to nothing fade back. In runs that did not record flows, the likely routes are marked instead: from the start to each species holding material, the path whose highest barrier is lowest.
  - Hovering a step shows it in words: from → to, the barrier and the barrier back, ΔG, the share of what leaves its start that goes that way, the energy level and the IRC check.
  - The key sits under the graph, each entry with a drawn sample, and lists only what the frame shows. Dashed lines and cards (g-xTB energy, DFT check to come) appear only in runs that have DFT energies.
  - From the live network, a simulation opens on itself in the calculation's Live tab (played and scrolled into view). The Live tab's kinetics table shows perceived SMILES for species the explorer left without one.

- **Web: a network expansion lands on its live network, which grows while it runs.**
  - Opening a network expansion (from Calculations, or right after Run) shows the live network, not the calculation page. Species appear as the explorer finds them, from the first one, before any kinetics.
  - Works with the explorer as it is on this branch: its kinetics refreshes are recorded with the job's clock, steps come from `live/events.jsonl`, and SMILES the explorer leaves empty (radicals) are perceived from each species' xyz (cached in `live/perceived_smiles.json`).
  - The side panel says what the explorer is doing now (busy workers, what each runs, work done) and has the ways in for a closer look: Reactor MD, Path searches, Results, Log, and the latest simulations as reactant → product, each opening its live view. The calculation page links back ("‹ The live network").
  - Runs without DFT steering are no longer greyed as "steering pending". Small networks stay together (capped spring length).

- **Web: the live network draws species as their structures, and works for any run.**
  - Each species is its 2D structure on a card whose area grows with the material it held (46–112 px). Hover a card for a large view with its name, energy and peak. Labels sit above the cards.
  - The side panel is "What forms" for every run: the main products as structures, named where they have an everyday name ("water + CO"), with their shares and how much of the start is left. A benchmark's measured selectivity shows only underneath, as validation.
  - A benchmark's named product (e.g. endo, both mirror twins) is one card. Species the explorer could not identify show only once they hold material.
  - Runs recorded before per-step flux (`step_list`) replay too: species from the kinetics snapshots, steps from `events.jsonl` (one per pair, its lowest barrier), edges without flux.
  - Three more examples from different chemistry: formic acid, acetic acid and methyl formate breaking down (1500 K explorer runs).

- **Web: the live network.** An explorer run (`mepd discovery expand`) watched as it grows, corrects itself and moves material: "Watch the network ›" on its calculation page, or the new example "Cp + methyl acrylate: watch the network grow" on Home.
  - One layout for the whole run, so species appear in place, newcomers ringed.
  - Node area grows with the material a species held. The starting mixture is a fixed mark, and a benchmark's products are named (endo, exo).
  - Open steps are coloured by the barrier the way material flows, as wide as their net flux, with dots flowing along them. Closed and replaced steps stay as faint dashes, and corrections flash on what they moved.
  - A selectivity gauge with the experimental range (benchmarks), counts, and a feed of corrections. A replay slider covers the whole run.
  - Frames whose energies wait for their DFT single points are greyed and tagged "steering pending". The end state is the last steered frame.
  - Running jobs record each kinetics refresh as a frame (`live/network_frames.jsonl`, plus `live/selectivity_frames.jsonl`). Endpoints: `GET /api/jobs/<id>/network-timeline` and `GET /api/examples/<slug>/timeline`. Replays pack with `python -m mepd.web.live_network` (`mepd/web/live_network.py`).

- **Web: the Reactor's Collide is the unbiased network generator's move.**
  - Between molecules, it pushes the two whole molecules into each other, where it used to drag one atom of each to their midpoint. The push is a capped force along one atom of each, spread over each molecule by mass (`langevin.pull_pairs` with `(i, j, A, B)`). With one molecule, or 30 % of the time, two of its atoms are pulled together.
  - The pick is `reactor_generator.collision_pair` itself, run inside the reactor process and timed in simulated fs (300 fs pushes). "keep colliding" repeats it on the generator's own schedule (gaps of ~200 fs).
  - The page shows the two molecules being pushed (blue and orange) and the line the push acts along.
  - New reactor commands `collide` and `auto_collide`. The browser-side picker is gone.

- **Web: theme switch.** Settings has Auto, Light and Dark, next to "All tools".

- **Web: a calculation reads as one sentence.** Each tool's card opens on what it will do, on what, and at which level: "Transition state from chloride + CBr to bromide + chloromethane at gxtb". It also shows how long it usually takes here (the median of earlier runs). Every setting stays one click away under Settings, which marks how many differ from the defaults.

- **Web: Explore › Landscape, the routes that matter as one energy diagram.**
  - Built from the last kinetics run: the starting mixture is a bar, and every step that carries material (at least 1 % of the busiest) is a hump over its TS to the next mixture.
  - Line width shows how much went that way, colour the barrier band, and each product carries its final share. Energies are relative to the start, at the basis the kinetics used.
  - Click a route to open its reaction.
  - The SN2 example now ships with its molecules optimized, so kinetics runs on it.

- **Web: Design's Move tool.**
  - Drag an atom to place it by hand: in the screen plane, or toward and away from you with Alt-drag. Nothing else moves or relaxes, so a TS guess or a contact stays as drawn.
  - New design edit `move` (`mepd/web/design.py`).

- **Web: the inspector has three tabs: Tools · Results · Method.**
  - **Tools:** what you can run on the selection.
  - **Results:** what is known (the detail, the 3D view, its calculations).
  - **Method:** how the selection's numbers were computed: level of theory, profile, wall time, what the calculation does and its pipeline, the settings that differ from the defaults (all of them on demand), caveats, and the command that reproduces it, with links to the calculation, its files, the manual and what to cite.
  - The chosen tab stays as the selection changes.

- **Web: reaction pages and the reaction player.**
  - Double-click a reaction (in Explore or the list), or use "Open: play its path", for its own page at `#/reaction/<edge>`.
  - The page shows the forward and reverse barriers and plays the path: 3D, energy profile and the bonds that form (blue) and break (orange), with their live lengths, all on one scrubber.
  - Space plays and the arrow keys step; there are Start / TS / End jumps.

- **Web: Explore shows what matters.**
  - Edges are coloured by barrier on one scale: under 10 kcal/mol teal, 10–20 amber, above 20 red and thinner.
  - After a kinetics run, a node's area grows with the material that passes through it and an edge's width with its net extent, both capped.
  - Reactions and Kinetics are now the canvas's view tabs, so the Analyze page lost its own switch.

- **Web: Home has three doors.**
  - **Learn:** the step-by-step path, as before.
  - **Start working:** type a SMILES, a name or a reaction and land in Explore; recent sessions; an "All tools" switch.
  - **Examples:** finished studies that open as your own copy. The first is the SN2 study.
  - Examples ship in `mepd/web/showcase/` and are packed with `python -m mepd.web.showcase_tool pack`; `GET /api/examples`, `POST /api/examples/<slug>/open`.
- **Web: lighter Explore.**
  - Structures show one status mark (● checked minimum, ◌ not optimized, ‡ TS, ✕ failed), with the words in the tooltip.
  - The graph toolbar is icons.
  - The legend has three entries.
  - With nothing selected, the right panel shows the workspace's counts and its fastest step.

- **Web: the Workbench shell.** One screen instead of seven top tabs.
  - **Layout:** a thin top bar (mepd → Home, the workspace, Learn, Settings); the structure list and inspector only on the workspace pages (Explore, Reactions, Kinetics, Calculations); a Calculations bar along the bottom (what is running, the level of theory, units).
  - **Drawers:** Settings (profiles, level of theory) and Learn (manual, references, your tools) open over the canvas, so the page underneath stays.
  - **Modes:** Design and the reactor get a mode bar with one way out (Done / Exit).
  - **Addresses:** every page has one (`#/explore`, `#/calc/<id>/live`, `#/design?d=settings`, …), so it can be linked, bookmarked and reloaded. Back and forward work as before.
  - **Esc:** goes up one level: the selection, then a drawer, then the page.
  - **Quests:** they still unlock tools, but no longer lock whole pages or bounce to the first screen.
  - **Removed:** the Playground layout and its font, because the Workbench replaces both layouts.
  - Design tokens (spacing, type, motion, chart colours) start in `static/shell.css`.

### Added
- **MINMAX path search (experimental; `mepd channels --method minmax`, web: the MINMAX method of the Transition state card).** One path search per elementary step, on the most promising guess, instead of a search per conformer pair:
  1. Both ends' conformers are sampled and minimized as for Reaction channels.
  2. Every reactant conformer builds the product, and every product conformer the reactant, once per atom-mapping mechanism (SLAPMapper's plus `--minmax-explore` explored ones, default 5).
  3. All (N + M) × mechanisms built pairs are scored by the GFN2-xTB peak of their geodesic interpolation, and only the lowest is path-minimized.
  4. When that path splits, each piece's two minima go through the same steps again before the piece is searched; a pool already sampled for the same species, in the same numbering, is reused.
  5. Then TS optimization, IRC and channel classification run as for Reaction channels, so the results page, the report export and Explore read it like a channels run.

  The search is one MSMEP tree (`pairs/pair_minmax/tree`) with MSMEP's own depth, cycle and stop limits; a new hook, `MSMEP._piece_chain`, lets it swap each split piece for its best pair. Each node's pools, ranked built pairs and choice are in `minmax/n<k>/` and `minmax.json`. Sample more paths does not extend a MINMAX run yet. Checked against Reaction channels runs on the same ends: a Ca²⁺-bound two-step reaction (GFN2-xTB, FSM-TS) gave the same two TSs (within 6e-5 Eh) with 3 path searches, 144 s against 297 s; 2-nitrophenyl acetate hydrolysis by one water (UMA, two steps) gave the same first TS and a second one 1.0 kcal/mol lower, 582 s against 518 s (searches one at a time); 2-nitrophenol + acetyl chloride (direct) gave the same TS, 147 s against 109 s. `mepd/minmax.py`, `mepd/msmep.py`, `mepd/channel_search.py`, `mepd/cli_channels.py`, `mepd/web/operations.py`; `tests/test_minmax.py`.
- **Web: Explore opens on a network map that stays readable at hundreds of reactions.** The old graph drew every structure (complexes as circles of their own), every edge (proposals never searched included) and a barrier label on each arrow, in a force layout. In a network grown from glycine (70 molecules, 237 reactions) that was a hairball of overlapping SMILES: H₂ takes part in 145 steps and water in 108, so most lines ran to the same two nodes, and the 10/20 kcal/mol colour bands made nearly every arrow red (most barriers there are 40–90). The map (`NetworkMap.js`):
  - draws each step as one arrow between the two molecules it is about, with the rest as tags (+ taken in, − given off, via); molecules that are only ever tags are listed under *Riding along*;
  - stands molecules in columns by the easiest way in from the start (the route whose highest barrier is lowest, 5 kcal/mol bins);
  - colours arrows on one scale over the workspace's own barriers (dark and thick is low), with a histogram of those barriers as the filter;
  - hides steps that were never searched, or searched without a TS, until you ask for them;
  - opens a clicked molecule's neighbourhood (made from on the left, turns into on the right, each partner labelled with its barrier and tags, a trail back);
  - lays out its easiest route as a strip.

  Names are common names or formulas, never SMILES. Phones open on the start's neighbourhood. *Graph* switches to the editable graph (connect, arrange, conditions, variants, kinetics sizing), and the choice is remembered. Manual page *Explore*.
- **Web: the landing's glycine network is a free-energy run.** Rerun with the explorer's free-energy fix (Astera cluster, 16 workers, 2.5 h): rates from free energies on all 1084 structures, DFT steering on every one, no gaps. Per glycine, CO₂ + methylamine 0.99 (the electronic run had methylcarbamic acid 0.81, an artefact of leaving out the entropy of splitting in two); the card's caveat is gone. The bundled replay `glycine-live` and the card's image are from this run.
- **Image builds no longer redo everything when axtb or linus main moves.** The runtime stage declared `AXTB_COMMIT` and `LINUS_COMMIT` at its top, and a stage's build args are part of the cache key of every `RUN` after them: each new linus or axtb commit (several a day) rebuilt every runtime layer from its first `apt-get`, exported all ~18 GB (2.5 min) and pushed them (4 min), so a deploy took ~16 min instead of ~3. The args are now declared just before the `ENV` that records them, so such a commit rebuilds only the small layers from its wheel up. The axtb and linus Rust build directories are now cache mounts, so a new commit recompiles only what changed (linus took 4.4 min from scratch). The first build after this change still rebuilds once.
- **Web: a new landing, a network first.** The first screen (canvas "mepd landing: grow a network") now asks for one molecule (glycine, ethanol, formaldehyde, HCN, *Draw one*, or a typed name or SMILES) and grows its reaction network: a network expansion at 1000 K over 1 min simulated (at room temperature glycine's lowest barrier is ~46 kcal/mol and nothing forms), opened in its live network view. Beside it, a finished network exactly as mepd shows it, not a staged animation: glycine's run (400 species, 1543 reactions; per glycine 0.81 methylcarbamic acid, 0.15 CO₂ + methylamine; 6 h on 2 workers), bundled as the replay example `glycine-live`, which *Open it* plays. Below, the finished networks of Examples. The Learn / Start working / Examples doors are gone; *Open the workbench* (every tool on, into Explore) and the *All tools* switch stay. On phones the picker comes first.
- **Web: every live network says how its numbers were made.** Under the strip, "How this was computed": the structures' level (geometries, TSs, IRCs), the energies the kinetics use (the DFT steering level and how many single points), the energies rates come from as used against those asked for, temperature, simulated time and phase, the barrier the run searched up to (its cutoff less the 10 kcal/mol margin) and the share of material that gets a species grown. When free energies were asked for and the kinetics ran on electronic ones (the explorer turns the whole network electronic when one structure lacks frequencies), a warning says so and what it means: the entropy of splitting in two is left out, so products that are two molecules are under-counted. Timelines carry it (`live_network.method_of`, also in replays); replays recorded without it say so. The landing's glycine card says it too: its rates came from electronic energies, so CO₂ + methylamine is under-counted at 1000 K.
- **Web: the live network reads a run's own record of its energies.** When the explorer records what its kinetics ran on (`steering.kinetics_energy_used`) and the structures whose free-energy correction failed (`steering.free_energy_gaps`), "How this was computed" reports those (a Gaps row: how many, and the steps closed through them) instead of reading the basis off the last frame. The landing's glycine card gives the size of its caveat: recomputed on free energies from the same network (final kinetics only, with the explorer's unreleased fix), CO₂ + methylamine is 0.93 and methylcarbamic acid almost none; a fresh run is pending.
- **Web: a finished network's clock ends when the run did.** Frames recorded after a run finished (a server that first read its end hours later) were stamped from the run's start, so glycine's 6-hour run replayed as 1198 minutes with its answer "held 910 min". A finished run's frames now end at its finish (`live_network.from_job`).
- **Landscape: shares of the starting mass that add up to 100 %, routes as deep as the material goes, and a warning beyond what was explored.** The percentages under the Landscape's states were each new species' final amount over all products, counted per molecule, while the tree stopped 3 steps from the start: at 1500 K on a 1000 K expansion they summed to 65 % (CO, 6 steps away, was never drawn, and H₂ counted where it only looked on). Each state now shows the share of the starting mass (molar masses; mass is conserved) that ends there, each species credited once (to the state its busiest drawn step makes it at, spectators excluded), with a line "Where the starting mass ends: drawn · unreacted · beyond the drawn routes (which species)". The tree follows the flow up to 8 steps deep (at most 28 states, 4 per state), widening and scrolling as it goes, and overlapping barrier labels step apart. Kinetics results carry `coverage` (`mepd.web.kinetics.coverage`): the kinetics-steered expansions behind the network (their temperature, time and barrier cutoff from summary.json's steering, the species their rounds expanded; a mixture's molecules count with it), the barrier crossed at these conditions, and the species holding material that no exploration expanded with their share of the mass. Three levels, from the run's access cutoff less its margin for the method's barrier error (10 kcal/mol, not recorded in summary.json yet), which is all that was searched past for sure: covered (these conditions cross no higher barrier), thin (within the margin only: a step whose barrier the run's method overestimated by more than cutoff − reach was never searched), beyond (past the cutoff). Kinetics and Landscape say so when it is thin or beyond, or when ≥ 1 % of the mass ends in unexpanded species; the Landscape marks those states "unexplored". Manual: Network expansion › Kinetics at other conditions.
- **Image builds no longer redo everything when axtb or linus main moves.** The runtime stage declared `AXTB_COMMIT` and `LINUS_COMMIT` at its top, and a stage's build args are part of the cache key of every `RUN` after them: each new linus or axtb commit (several a day) rebuilt every runtime layer from its first `apt-get`, exported all ~18 GB (2.5 min) and pushed them (4 min), so a deploy took ~16 min instead of ~3. The args are now declared just before the `ENV` that records them, so such a commit rebuilds only the small layers from its wheel up. The axtb and linus Rust build directories are now cache mounts, so a new commit recompiles only what changed (linus took 4.4 min from scratch). The first build after this change still rebuilds once.
- **Web: a new landing, a network first.** The first screen (canvas "mepd landing: grow a network") now asks for one molecule (glycine, ethanol, formaldehyde, HCN, *Draw one*, or a typed name or SMILES) and grows its reaction network: a network expansion at 1000 K over 1 min simulated (at room temperature glycine's lowest barrier is ~46 kcal/mol and nothing forms), opened in its live network view. Beside it, a finished network exactly as mepd shows it, not a staged animation: glycine's run (400 species, 1543 reactions; per glycine 0.81 methylcarbamic acid, 0.15 CO₂ + methylamine; 6 h on 2 workers), bundled as the replay example `glycine-live`, which *Open it* plays. Below, the finished networks of Examples. The Learn / Start working / Examples doors are gone; *Open the workbench* (every tool on, into Explore) and the *All tools* switch stay. On phones the picker comes first.
- **Web: every live network says how its numbers were made.** Under the strip, "How this was computed": the structures' level (geometries, TSs, IRCs), the energies the kinetics use (the DFT steering level and how many single points), the energies rates come from as used against those asked for, temperature, simulated time and phase, the barrier the run searched up to (its cutoff less the 10 kcal/mol margin) and the share of material that gets a species grown. When free energies were asked for and the kinetics ran on electronic ones (the explorer turns the whole network electronic when one structure lacks frequencies), a warning says so and what it means: the entropy of splitting in two is left out, so products that are two molecules are under-counted. Timelines carry it (`live_network.method_of`, also in replays); replays recorded without it say so. The landing's glycine card says it too: its rates came from electronic energies, so CO₂ + methylamine is under-counted at 1000 K.
- **Web: the live network reads a run's own record of its energies.** When the explorer records what its kinetics ran on (`steering.kinetics_energy_used`) and the structures whose free-energy correction failed (`steering.free_energy_gaps`), "How this was computed" reports those (a Gaps row: how many, and the steps closed through them) instead of reading the basis off the last frame. The landing's glycine card gives the size of its caveat: recomputed on free energies from the same network (final kinetics only, with the explorer's unreleased fix), CO₂ + methylamine is 0.93 and methylcarbamic acid almost none; a fresh run is pending.
- **Web: a finished network's clock ends when the run did.** Frames recorded after a run finished (a server that first read its end hours later) were stamped from the run's start, so glycine's 6-hour run replayed as 1198 minutes with its answer "held 910 min". A finished run's frames now end at its finish (`live_network.from_job`).
- **Landscape: shares of the starting mass that add up to 100 %, routes as deep as the material goes, and a warning beyond what was explored.** The percentages under the Landscape's states were each new species' final amount over all products, counted per molecule, while the tree stopped 3 steps from the start: at 1500 K on a 1000 K expansion they summed to 65 % (CO, 6 steps away, was never drawn, and H₂ counted where it only looked on). Each state now shows the share of the starting mass (molar masses; mass is conserved) that ends there, each species credited once (to the state its busiest drawn step makes it at, spectators excluded), with a line "Where the starting mass ends: drawn · unreacted · beyond the drawn routes (which species)". The tree follows the flow up to 8 steps deep (at most 28 states, 4 per state), widening and scrolling as it goes, and overlapping barrier labels step apart. Kinetics results carry `coverage` (`mepd.web.kinetics.coverage`): the kinetics-steered expansions behind the network (their temperature, time and barrier cutoff from summary.json's steering, the species their rounds expanded; a mixture's molecules count with it), the barrier crossed at these conditions, and the species holding material that no exploration expanded with their share of the mass. Three levels, from the run's access cutoff less its margin for the method's barrier error (10 kcal/mol, not recorded in summary.json yet), which is all that was searched past for sure: covered (these conditions cross no higher barrier), thin (within the margin only: a step whose barrier the run's method overestimated by more than cutoff − reach was never searched), beyond (past the cutoff). Kinetics and Landscape say so when it is thin or beyond, or when ≥ 1 % of the mass ends in unexpanded species; the Landscape marks those states "unexplored". Manual: Network expansion › Kinetics at other conditions.
- **Web: a new landing, a network first.** The first screen (canvas "mepd landing: grow a network") now asks for one molecule (glycine, ethanol, formaldehyde, HCN, *Draw one*, or a typed name or SMILES) and grows its reaction network: a network expansion at 1000 K over 1 min simulated (at room temperature glycine's lowest barrier is ~46 kcal/mol and nothing forms), opened in its live network view. Beside it, a finished network exactly as mepd shows it, not a staged animation: glycine's run (400 species, 1543 reactions; per glycine 0.81 methylcarbamic acid, 0.15 CO₂ + methylamine; 6 h on 2 workers), bundled as the replay example `glycine-live`, which *Open it* plays. Below, the finished networks of Examples. The Learn / Start working / Examples doors are gone; *Open the workbench* (every tool on, into Explore) and the *All tools* switch stay. On phones the picker comes first. The landing's glycine card says how it was computed: its rates came from electronic energies, so CO₂ + methylamine is under-counted; recomputed on free energies from the same network (final kinetics only), CO₂ + methylamine is 0.93, and a fresh free-energy run is pending.
- **Web: every live network says how its numbers were made.** Under the strip, "How this was computed": the structures' level (geometries, TSs, IRCs), the energies the kinetics use (the DFT steering level and how many single points), the energies rates come from as used against those asked for, temperature, simulated time and phase, the barrier the run searched up to (its cutoff less the 10 kcal/mol margin) and the share of material that gets a species grown. When free energies were asked for and the kinetics ran on electronic ones, a warning says so and what it means: the entropy of splitting in two is left out, so products that are two molecules are under-counted. When the explorer records what its kinetics ran on (`steering.kinetics_energy_used`) and the structures whose free-energy correction failed (`steering.free_energy_gaps`), those are reported (a Gaps row). Timelines carry it (`live_network.method_of`, also in replays); replays recorded without it say so.
- **Web: a finished network's clock ends when the run did.** Frames recorded after a run finished (a server that first read its end hours later) were stamped from the run's start, so a 6-hour run replayed as 1198 minutes. A finished run's frames now end at its finish (`live_network.from_job`).
- **Landscape: shares of the starting mass that add up to 100 %, routes as deep as the material goes, and a warning beyond what was explored.** The percentages under the Landscape's states were each new species' final amount over all products, counted per molecule, while the tree stopped 3 steps from the start: at 1500 K on a 1000 K expansion they summed to 65 % (CO, 6 steps away, was never drawn, and H₂ counted where it only looked on). Each state now shows the share of the starting mass (molar masses; mass is conserved) that ends there, each species credited once (to the state its busiest drawn step makes it at, spectators excluded), with a line "Where the starting mass ends: drawn · unreacted · beyond the drawn routes (which species)". The tree follows the flow up to 8 steps deep (at most 28 states, 4 per state), widening and scrolling as it goes, and overlapping barrier labels step apart. Kinetics results carry `coverage` (`mepd.web.kinetics.coverage`): the kinetics-steered expansions behind the network (their temperature, time and barrier cutoff from summary.json's steering, the species their rounds expanded; a mixture's molecules count with it), the barrier crossed at these conditions, and the species holding material that no exploration expanded with their share of the mass. Three levels, from the run's access cutoff less its margin for the method's barrier error (10 kcal/mol, not recorded in summary.json yet), which is all that was searched past for sure: covered (these conditions cross no higher barrier), thin (within the margin only: a step whose barrier the run's method overestimated by more than cutoff − reach was never searched), beyond (past the cutoff). Kinetics and Landscape say so when it is thin or beyond, or when ≥ 1 % of the mass ends in unexpanded species; the Landscape marks those states "unexplored". Manual: Network expansion › Kinetics at other conditions.

- **The xtb engine computes GFN2-xTB in axtb, in this process, by default.** `engine_name = "xtb"` gets a `backend` choice (`[xtb_engine_kwds] backend`; the profile form's xTB settings): "axtb" computes GFN2-xTB with `axtb.Calculator("gfn2")` in xtb 6.7.1's conventions (no program start per call, analytic Hessians), "xtb" runs the xtb program; automatic (the default) is axtb where it is installed. GFN1-xTB runs the program (axtb has no GFN1), and so does every calculation with point charges (electrostatically embedded QM/MM): axtb has no embedding. Each SCF starts from GFN2's own guess, as the program's does, so repeated calls give the same bits (axtb's default start, the previous geometry's wavefunction, moved results by ~1e-9 Eh); hot MD's `reuse_scc_guess` keeps the previous one. The program's SCC ladder is kept: an SCF that needs Fermi smearing is retried at 1000 and 3000 K, and that temperature is held from then on. The g-xTB engine with `add_gxtb_flag = false` (GFN2-xTB) now runs in axtb too, instead of refusing ("axtb computes g-xTB only"). Checked against the xtb program on 7 structures (neutral, charged ±1, a doublet, a triplet, a 16-atom TS region, a planar molecule) and 2 in ALPB water: energies within 1.7e-10 Eh and gradients within 1.6e-9 Eh/bohr of both the 6.7.1 release (the web image's) and g-xTB's 6.7.1 build. axtb's analytic Hessians agree with finite differences of its own gradients, and of g-xTB's build, to 3.8e-4 Eh/bohr² or better (the finite-difference error). The 6.7.1 release's finite-difference Hessians differ by up to 2e-2 Eh/bohr² for the methyl radical and planar water: its gradient leaves out a term for atoms sharing a coordinate (xtb PR #1208), which axtb and g-xTB's build include. A minimization (formic acid), and a TS optimization with an IRC (HCN to HNC, one imaginary mode at 1426i cm⁻¹, IRC ends HNC and HCN), give the program backend's results to 1e-10 Eh, 8x faster. Records in `runs/web-xtb-axtb/`.
- **Web: the steering level is in plain sight.** A network expansion's "Steer with the profile" is no longer under Advanced: it shows whenever the expansion steers by access. The job page and the Method chips name it ("steering linus · ωB97X-D3BJ/def2-TZVP (built in)", or "none (the run's own level)"). The Profiles page lists mepd's built-in linus profile after the workspace's, read-only: its settings and TOML can be read, and Save as… copies it into a profile of your own. The profile form knows the program `linus`.
- **Web: linus is the default steering level of network expansions on mepd.afh.org.** The expansion form's "Steer with the profile" offers a built-in profile, *linus · ωB97X-D3BJ/def2-TZVP (built in)*, above the workspace's saved ones, and defaults to it where linus is installed (the web image). Elsewhere nothing changes: no built-in profile is offered and the default stays none (the run's own level). The profile is the explorer team's gated steering settings (sb-t22: equal accuracy and recall to ORCA RIJCOSX on all 8 scoreboard systems, 5-8x faster per point): linus in process through qccompute, RI-JK, 1 thread, `memory_gb = 1.5`. The only change is the grid, linus's own `linus:2` instead of `orca:2`: the ORCA-measured data `orca:2` needs is internal to linus and not shipped. On the isoprene + methyl acrylate box the two grids differ by 0.004 kcal/mol. Run again of an older job keeps the steering it had, and forms only remember steering someone chose. A job naming the built-in profile where linus is missing says so. `mepd/web/steering.py`; `tests/test_steering_web.py`.
- **Image: axtb and linus follow their main branches.** Each CI build resolves the current `main` of `atomsforhumanity/axtb` and of `atomsforhumanity/linus` (private; read through the deploy key in the `LINUS_DEPLOY_KEY` secret) and builds those commits. A stage rebuilds exactly when its main moves, and the image records the commits in `MEPD_AXTB_COMMIT` and `MEPD_LINUS_COMMIT`; its self-check prints them with a water energy from each. Before this, the Dockerfile pinned axtb 59cc1a4, which no longer exists on GitHub because axtb's main was rewritten, so a build without the runner's cache would have failed. axtb main (533d623) against 59cc1a4, at mepd's settings, on 5 structures (5-25 atoms, one with a metal): g-xTB energies within 2.3e-13 Eh, gradients within 5.1e-15 Eh/bohr and Hessians within 7.4e-10 Eh/bohr²; GFN2 energies within 2.1e-14 Eh. Each build reran alone is bit-identical. linus is built against the image's axtb: its DFT-D4 crate is patched to that axtb tree, and its two D4 calls are ported to axtb main's API (`deploy/docker/linus-d4-axtb-main.patch`, applied only while linus still has the old calls; upstream as atomsforhumanity/linus#1). With that build, the gated `orca:2` profile reproduces the explorer team's isoprene + methyl acrylate energy to 2.5e-13 Eh. axtb's wheel is built with `--auditwheel skip`, because its manylinux_2_28 declaration fails on the image's newer glibc. `CARGO_BUILD_JOBS` caps the Rust builds.

- **QM-region Hessians of QM/MM systems from analytic Hessians (mepd#42).** `QMMMEngine.hessian_block` builds the Hessian over chosen atoms (the QM region, its link partners) with every other atom held, without differentiating the QM/MM gradient: H = J^T H_QM(model) J + d2E_low(real) - J^T d2E_low(model) J (subtractive) or J^T H_QM J + d2E_MM (additive). J maps the model system, link hydrogens included, onto the real atoms (`QMMMRegion.model_jacobian`); it is constant because a link atom sits at a fixed fraction of its cut bond. H_QM is the QM engine's analytic Hessian (g-xTB in axtb), so no displaced SCF puts noise into the block. The environment's part is analytic for GFN-FF in axtb (the real system's whole Hessian while it fits in half the free memory, about 10 gradients' time: 8.9 s and 1.3 GB at 3000 atoms on 4 threads; central differences of its gradient over the block's atoms beyond that), and central differences of the cheap force-field gradient for AMBER/OpenMM and xtb; restraints likewise. The microiterative TS search's starting Hessian and its reaction-mode check (`MicroIterations.qm_modes`) and the partial Hessians of frequencies (`FrozenAtomsEngine`) use it, and fall back to finite differences of the QM/MM gradient where it does not apply: electrostatic embedding (the QM Hessian would need the point charges' response, which axtb lacks) and QM engines without analytic Hessians. Against those finite differences: acetate in water cut at its C-C bond (313 atoms, link atom included) within 1.3e-5 Eh/bohr^2; caffeine in a 741-atom water shell, partial-Hessian frequencies within 0.4 cm^-1, 1.1 s against 3.6 s; the AMBER test system's QM-region eigenvalues within 5e-3 eV/A^2. The gain grows with the QM region: one QM Hessian replaces 6 QM/MM gradients per QM atom (540 gradients for the KSI steps).

- **Explorer: one MD generator, the nanoreactor, with its forces switched on and off.** `mepd discovery expand
  --generator nanoreactor --generator-option forces=piston,collide` (or `forces=piston`, `forces=collide`): Langevin
  MD on axtb in the soft wall, where the piston squeezes the wall and collide pulls two molecules (or two atoms of
  one) together. `forces=piston,collide` runs the reactor and `forces=collide` collide, unchanged (the same products
  with the same seeds); `forces=piston` is the reactor's MD without its pulls (`pull_fs`, `gap_fs`, `k`,
  `intra_hops` are refused). `reactor` and `collide` stay as they were, and `nanoreactor` without `forces` is still
  xtb's piston MD. With `embedded=true` (a QM/MM system's MD with QM/MM forces) only `forces=piston`.
  (`generators.resolve_forces`, applied by the CLI, so `discovery mixture` too.)
- **Explorer: collide's trajectories are streamed to the web's Reactor view.** Each collision's MD (the pull and the
  free run, not the quench) is written as it runs into `<output>/reactor/run_kk`, as the reactor's trajectories are
  (`md/segment_kkk.xyz`, `md/schedule.json`, `live_events.json`, `md/done`); the products are the same.
  Every trajectory's `md/schedule.json` also lists its `forces` and its `pulls` (`t0_fs`, `t1_fs`, `atoms`, and the
  two `molecules` pushed together, or the bond a collision drags apart as `push`), the reactor's appended as each
  pull starts.
- **`mepd discovery expand --known <folder>` (repeatable): a follow-up expansion reuses what earlier expansions at its level of theory found and computed.** Each folder is an earlier expand's output; it is used only if its `provenance.json`'s `level_key` is this run's, and only if the seed is one of its species (its atoms are mapped onto the seed's, as mepd maps endpoints; a seed that is a known species takes its structure and energy, no minimization). Its species join the network as they are (no re-optimization; a proposal that lands on one is not minimized), its steps with their TS and IRC files (written to `ts/known<k>_<label>.xyz` in this run's atom order): a pair with a known step gets no new TS or path search, an unverified one still gets its IRC check, a pair it channel-sampled is not sampled again, and the species its generator ran on are not expanded again (the seed is). Its steering single points (same steering level) and Hessian corrections (same temperature and standard state, from its `expand_state.pkl`) are taken by their cache keys, so the live kinetics, the access cutoff and steering start from its network. A folder at another level, another charge, or with no species to map is said and skipped. `summary.json` records under `known` which folders were used or skipped and why, and how many species, steps, single points and Hessians each gave; `--resume` with other known folders (or changed ones) is refused. Live view: species and steps taken from a known run carry `"known": true` in their `species`/`step` events. Known species don't count towards `--max-species`.

- **Web: Reacting mixture (experimental).** `mepd discovery mixture` from the network card, on several selected molecules: one explorer run per combination of the feed molecules (copies of one included: A + A, so a molecule's reactions with itself are in the model) and, generation by generation, per populated product next to each feed molecule (growth), merged into one network of molecules with mass-action kinetics. Its form has the expansion's stages (grow each seed by collision MD, bond enumeration, Reactor MD or CREST msreact; molecules per seed, generations, threshold, conditions and concentrations; continuous, workers, time per seed). Its page (#/network/<job>) follows mixture.json as seeds merge: molecules as structures sized by their peak amount, reactions as dots joining reactants and products (×2 for a molecule twice, dashed for one on both sides), coloured by barrier and sized by the amount converted, what forms and the seeds' progress. Experimental: the mixture explorer is not yet benchmarked (the explorer team is adding it to their scoreboard). Demo: capped (4 workers, 2 molecules per seed, 2 generations, 15 min per seed).

- **qcopt, AFH's optimizer, for g-xTB minimizations, TS searches and IRCs** (`GXTBCalculator(minimizer="qcopt",
  ts_optimizer="qcopt")`, or `minimizer = "qcopt"` and `ts_optimizer = "qcopt"` in `[gxtb_engine_kwds]`). The
  defaults are unchanged (Sella); `ts_optimizer` is a new field (`"sella"` or `"qcopt"`).
  - qcopt (github.com/atomsforhumanity/qcopt, on PyPI) minimizes by RS-RFO and climbs by RS-P-RFO in TRIC
    coordinates, with TS-BFGS updates, and follows IRCs by Gonzalez-Schlegel steps. `mepd.engines._qcopt` runs it
    on the engine's gradients and Hessians.
  - On qcopt 0.2.0's own benchmark (100 Reaction-QM reactions, g-xTB from axtb at SCF accuracy 0.01): every TS
    search reached a first-order saddle with a median of 12 gradients (Sella 16.5); 197 of 200 minimizations
    reached a true minimum with a median of 33.5 (Sella 191, 143.5); IRCs, their ends minimized, ended in the same
    minima as Sella's in 94 of 100 with a median of 349.5 gradients (Sella 848).
  - Inside mepd (`mepd.find_ts`, then `mepd.irc` with its ends minimized and frequency-checked; g-xTB from axtb,
    mepd's defaults otherwise; Reaction-QM rxn_000-099, both optimizers set for every step; qcopt 0.2.0, Sella
    2.6.0; all 100 runs counted):

    | | qcopt | Sella |
    |---|---|---|
    | Errors | 0 | 1 (an IRC end whose minimization stopped at a saddle point) |
    | TS searches ending with one imaginary mode | 100 | 100 |
    | TS search, median gradients (Hessians) | 14 (2) | 19 (2) |
    | IRC with its ends minimized, median gradients (Hessians) | 303 (5) | 717 (2) |
    | Total time, TS searches / IRCs | 201 s / 1,099 s | 254 s / 1,428 s |
    | IRCs connecting Reaction-QM's reactant and product (bond graph) | 69 | 52 |

    96 of the 100 TS searches found the same saddle as Sella (within 0.01 kcal/mol and 0.01 Angstrom). Most of
    the difference in connections is the Sella IRC issue under Known issues.
  - Sella's keywords carry over: `fmax` (eV/Angstrom), `maxiter`/`steps`, and for IRCs `dx` (Sella's step,
    Angstrom amu^1/2); `keep_going` is ignored, and so is geomeTRIC's `coordsys`, which mepd's CLI adds to every
    minimization. Sella-only options raise `ValueError`.
  - A run that runs out of steps raises `GeometryOptimizationNotConvergedError` with `.structure`, so `find_ts`
    goes on from where it stopped, as with Sella.
  - Minimizations start from Lindh's model Hessian (an exact g-xTB Hessian costs about 38 gradients and did not pay
    for itself on the 200 minimizations), or from g-xTB's with `hessian_every`; TS searches and IRCs start from
    g-xTB's Hessian.
  - Needs Python 3.11 or later, like the current qc* packages; the `gxtb` and `ase` extras install it there.

- **Explorer, async: the rotamers of every TS the kinetics use.** Once a step's TS has its IRC (open within the
  cutoff, touching a populated species), its rotatable bonds outside the reacting core (the bonds its IRC ends
  don't share) are turned -- 180 degrees, or 120 and 240 when both atoms are saturated; each bond alone and each
  pair together -- and each guess is a TS search of the queue (`rotamer` jobs, rank 1, in its forked workers).
  A rotamer TS that keeps the core's distances (0.3 A, as `mepd conformers --ts`) is one more TS of the step,
  IRC-checked like any; it gets no rotamers of its own, and a failed IRC drops it without a path search.
  `mepd.discovery.network_expansion.ts_rotamer_guesses`.
  - Why: an adduct's single TS is the conformer its proposal happened to be in. In the F0007 baseline (Cp +
    methyl acrylate, 10 runs) the endo step went through endo s-trans (1.5 kcal/mol over endo s-cis) and the exo
    step through the ester-E conformer (7 kcal/mol over exo s-cis): +5.5 kcal/mol on endo:exo. Turning those
    two TSs' acrylate and ester bonds (6 TS searches, ~3 s each with axtb) gives endo s-cis, exo s-cis and exo
    s-trans, the four conformers of the tracing ceiling; conformer-pair channel sampling of the same steps
    gave endo s-cis once in 16 pairs.

- **Explorer, async: a species first found as an IRC's end is connected from the species the search was asked
  from.** When a fast TS (or a conformer pair's) of pair (i, j) has an IRC ending in a species no proposal made,
  within the cutoff, the pair (i, that species) joins the queue like a proposal's. In the develop baseline 11 of
  the 16 channels found but not connected (F0007 6, isoprene_ma 2, cb_diester 2, cp_mbl 1) were such species:
  adducts that entered only as the end of a TS between two other species, 48-81 kcal/mol up.

- **g-xTB from axtb, in process** (`[gxtb_engine_kwds] backend = "axtb"`, with `axtb_conventions = "gxtb"` to
  reproduce the g-xTB 2.0.1 program). axtb (atomsforhumanity/axtb) is AFH's Rust reimplementation of g-xTB 2.0.1:
  energies and gradients come from this process with no program start per call, and Hessians are analytic.
  - With `"gxtb"` conventions it matches the program to ~1e-12 Eh (energies), ~1e-9 Eh/bohr (gradients) and
    ~0.2 cm-1 (frequencies).
  - On a formic acid explorer run (reactor, async, 4 workers, same seed) it gave the same network and selectivity
    (27.62 against 27.61). Time inside g-xTB fell from 305 s to 13.5 s (median call 34 ms to 1.1 ms), and the run
    from 282 s to 176 s.
  - Needs the `axtb` package (a wheel; not a mepd dependency). It takes only `--etemp/--acc/--iterations` in
    `extra_args` and doesn't run the program's own optimizer (`minimizer = "xtb"`).
  - The Docker image builds axtb from source (github.com/atomsforhumanity/axtb at `AXTB_COMMIT`;
    `--build-arg AXTB_COMMIT=` leaves it out), and `mepd-entrypoint check` compares its g-xTB energy with the
    program's.
  - The default backend is still the program (`"xtb"`). In the web app: Profiles › g-xTB › Backend (with a "?"
    explanation), and a note when axtb isn't installed. A workspace counts both backends as one g-xTB level.
  - A job's kept orbitals (the viewer's Whole, Fragments and Bonds) are axtb's own Molden files, kept as method
    `axtb` with the label g-xTB: a g-xTB session finds them, and each is read with axtb's conventions. Read as
    the program's, formamide's HOMO was off by up to 44% of its peak value; read as axtb's it matches the program's to 2e-8.

- **Molden files with spherical d and f functions in the orbital viewer** (`[5D]`, `[7F]`, `[5D7F]`,
  `[5D10F]`, in any order and case, e.g. PySCF's `[5d][7f][9g]`): `parse_molden` rewrites each orbital
  over the Cartesian functions of the same shells (Molden's order d0, d+1, d-1, d+2, d-2 and f0 ... f-3,
  normalized real solid harmonics), so `evaluate` and the fragment-orbital overlaps are unchanged; it
  used to refuse such files. Spherical g functions are still refused. A new method `axtb` reads the
  files axtb writes (GFN2-xTB, g-xTB v1.1/2.0.1; spherical by default, Cartesian with
  `molden="cartesian"`) with the Molden convention (normalized primitives, each component normalized, as
  TeraChem); `run_molden` runs no axtb single point, the files come from kept runs. A spherical file and
  the Cartesian file of the same calculation give the same orbital values on a grid to 1e-7 relative
  (identical in single precision) for CH3Cl (GFN2-xTB, g-xTB 2.0.1) and CeH4 (g-xTB 2.0.1, f functions);
  the gfn2, gxtb and terachem readings are byte-identical to before.
- **Bond orbitals** (Orbitals › Bonds, beside Whole and Fragments, in every 3D view and in Design): the
  whole system's filled orbitals as its bonds and lone pairs (Knizia's intrinsic bond orbitals, built on
  intrinsic atomic orbitals; xtb's own minimal valence shells, d and f as pure functions, or MINAO as the
  reference, exponent 2), from the same orbitals the Whole view uses, Cartesian or spherical files (axtb's). On a finished path every orbital is followed from frame to frame;
  the few that change are the mechanism's curly arrows, drawn as the path of each one's centroid, with how
  much each has moved frame by frame and the atoms' charge change (Knizia & Klein's electron flow). Kept in
  `<workspace>/orbitals/bonds/`. `POST /api/bond-orbitals`, `POST /api/bond-orbitals/path`,
  `mepd.bond_orbitals`; manual: /manual/orbitals#bond-orbitals.
- **Bond orbitals explained in place**: a colour-keyed "Arrows" legend under the viewer (click an entry to draw
  that orbital), hover tags naming each arrow and how far its pair has moved, and "?" explanations of the bond
  orbitals, the arrows and Δq, each linking to the manual and to the References tab. The manual's new
  "What the arrows mean" section has a labelled diagram (tail, head, dot) and a table of every part. A "?"
  explanation (static/explain.json) can now link its manual section (`manual`: "page#anchor"; checked by
  tests/test_manual.py).
- **Harmonic distance restraints** (`[[restraints]]` in a profile: `atoms = [i, j]`, `distance` in Å,
  `force_constant` in kcal/mol/Å², 500 by default) on any engine; on QM/MM inside the QM/MM energy, so
  microiterative optimizations hold them (QM atoms cannot be frozen). E.g. hold a C-H at 1.10 Å while a
  Michaelis complex minimizes. `mepd optimize` reports each restraint's distance and energy. (#26)
- **Counterions in `mepd qmmm protein-build`** (on by default; `--no-counterions`, `--ion-min-distance`):
  Na+/Cl- neutralize the force-field charge acting on the QM region (QM side chains' own charge left
  out), each ion beside a charged group at least 10 Å from the QM region; the system then carries the QM
  region's charge. The command reports that charge before and after and the system charge. Without them the
  KSI dimer's net -12 acted on the QM region unscreened. (#28)
- **`mepd channels` on QM/MM steps**: conformers of the QM region in its environment, by MD of the QM
  atoms with QM/MM forces (`--qmmm-temperature`, `--qmmm-md-ps`) and QM/MM minimization; pairs searched
  with the environment matched and marched as in `mepd run`; no atom mapping or mirror-image merge. (#27)
- **A check that a TS is the reaction's**: after `run --use-tsopt` on QM/MM, the TS's imaginary mode
  must overlap the path tangent (QM-region Hessian, environment held), and after any IRC its two ends
  must be different species. A TS that fails is reported (`<label>_check_failed.txt`, web results). (#25)
- **A mepd agent skill** packaged as a Claude Code plugin (`plugin/`: SKILL.md, LESSONS.md) for the AFH
  research-skills catalog. (#16)

- **Explorer, async: it stops when the kinetics converge or a budget runs out, not at a depth.** `--rounds` no
  longer caps how far from the seed a species may be expanded: the queue ends when the live kinetics ask for
  nothing more ("converged"), or when `--time-budget` (seconds), `--max-species` or a stop request (the web's
  Stop & analyze) runs out -- then no new job starts, the running ones are cancelled, and the network so far is
  written with its kinetics. The round record's `stopped` says which. Web: "Time budget (h)" in the form.
- **Explorer: IRC paths are kept whole and drawn.** An IRC check writes the full path through the TS
  (minimized ends included) with its energies (`ts/<label>_irc.xyz` + `.energies`; it kept only the two
  ends) and links it to its step, so the web shows each step's IRC, not only its TS. A running async
  expansion writes its network so far (`summary_partial.json`) as it saves, and the web reads it.
- **Web: the reactor generator's MD, live.** Each trajectory is written as it runs into
  `<output>/reactor/run_kk` (segments, piston schedule, events), so the job's Reactor tab plays it.
- **Web: run the async explorer live.** Network expansion has a "Reactor, live" method (the reactor
  generator, access steering, `--schedule async`; cutoff temperature and time, standard state, and a saved
  profile to steer with). Its Live tab shows the job queue (workers busy; running, waiting, done and failed
  jobs of each kind; what each running job is) and the live kinetics (each species' population, which are
  populated and expanded, how many steering single points are back), beside the species and steps that
  already join Explore as they are found.
- **Explorer, async: channel sampling is conformer pairs in the queue.** A step's sampling job only builds
  conformers and atom-mapped conformer pairs (`run_channels` with `conformers_only` returns them); each pair
  is then connected like any pair, a fast TS first and a path search (queue pieces) only if that fails.
- **Explorer, `--schedule async`: no stage waits for another.** IRC checks, channel sampling, the pieces
  channel searches leave at their depth limit and steering single points are jobs of the connector's one
  queue, each queued the moment the live kinetics ask for it; the end-of-cycle stages (and the cycles)
  are gone. The live kinetics that pick what runs next are steered by the single points back so far
  (they were the explorer's own level until a cycle ended). Formic acid at 1500 K, 2 workers: 7 min.
- **Generators tell diastereomers apart, and the reactor generator stops when its products converge.**
  The reactor, nanoreactor and collide generators key products by bond graph plus stereo SMILES
  (endo and exo were one product). The reactor generator runs batches of `n_seeds` trajectories until at
  most `unseen` (5%) of its events gave a product seen only once (Good-Turing), at most `max_batches` (4).
- **Explorer: the `reactor` generator, the interactive Reactor unattended** (`mepd/discovery/reactor_generator.py`).
  Langevin MD on GFN2-xTB in the nanoreactor's wall with the piston swinging it (the Reactor's cycle), while
  Collide every so often (200 fs apart on average, 300 fs each) pushes two molecules picked at random
  together, or pulls two atoms of one molecule toward their moving midpoint (whole molecules: see Changed).
  Nothing chooses the chemistry; events are read with the nanoreactor's detection,
  and the structure after each is a proposal. Within one molecule any pair two or more bonds apart may be
  pulled, H-H included (the Reactor's own rule left formic acid one pair, an H shift). `--generator reactor`;
  formic acid at 1500 K: CO + H2O and CO2 + H2 from 16 trajectories of 5 ps in ~10 s.
- **Explorer: channel sampling for every proposed product.** Each pair a generator proposes from a
  populated species gets `mepd channels` (conformers of both ends, mechanisms), whatever its single TS
  found. Formic acid: the single TS for HCOOH -> CO + H2O had landed on the carbene's step and the direct
  four-centre TS was never searched; its channels find it.
- **Explorer: channel searches ice the pieces of a split** (`path_min_inputs.defer_split_pieces` in MSMEP;
  `--channels-max-depth` now defaults to 0). Each mechanism's path is minimized; where it splits, its pieces
  come back unminimized and each is searched only once the kinetics put material at one of its ends, like
  the connector's own pieces.
- **Explorer: path-search pieces nothing reaches are iced, not dropped** (`mepd/discovery/horizontal.py`). A
  piece below a split waits until the kinetics put material at one of its ends; one still unreached when the
  connect queue runs dry is kept with its place in its pair's search, and every later connect call (each
  round's, and calls with no pairs of their own) queues it again, so a step found later that sends flux its
  way thaws it. Pieces the channel searches leave at their depth limit are kept the same way and asked again
  every round. Both survive `--resume` (`expand_state.pkl`). Rounds record `iced_pieces` and the deferred
  pieces still `iced`.
- **Explorer without rounds** (`discovery expand --schedule async`, with `--steer access` and the fast
  connect queue): a species' proposals are a job in the connect queue's pool, started the moment the live
  kinetics populate it within reach, and the pairs to its products join the same queue as they come in. The
  queue ends when nothing runs and nothing more can be reached; IRC checks and channel sampling then run on
  what it found, and the queue runs again if they open anything (one `rounds` record per such cycle).
  `--rounds` caps how many steps from the seed a species may lie to be expanded. Not yet for `--target`,
  QM/MM systems or a products file. Formic acid (1500 K, collide): the same network and branching as rounds,
  46 s instead of 58 s on 4 workers. The queue takes the caller's own jobs (`register`, `submit`) and new
  pairs while it runs (`add_pairs`).
- **Mixtures without generation barriers** (`discovery mixture --continuous`, the default; `--by-generation`
  restores the old order): each finished seed is merged and its kinetics run at once, and a product they
  populate is paired with each feed molecule right away. Lower generations start first; a queued product
  seed starts only while the latest merge still populates its product, else it is iced and asked again after
  each merge (never run if it stays unpopulated). Seeds run `--schedule async` unless `--target` is given.
- **Explorer: the live gate that decides which waiting pieces run uses free energies** when the kinetics do
  (quasi-RRHO at the explorer's level, not the steering level's single points); it used electronic energies.
  Each TS's thermal correction is computed by the worker job that found it, so the gate doesn't stop the queue
  for a Hessian each time a TS comes in.

- **ORCA engine** (`engine_name = "orca"`, `orca_engine_kwds`; `mepd/engines/orca.py`): minimizations and TS
  searches run in ORCA's own optimizers (OptTS from an analytic Hessian, renewed every `ts_hessian_every`
  steps), Hessians are ORCA's analytic ones, and the IRC is mepd's (Sella) on ORCA gradients. Inputs and
  outputs go through qccodec; ORCA runs by its full path. The executable is `executable`, `$MEPD_ORCA`,
  `/opt/orca/orca` or `orca` on PATH, only with ORCA's own programs beside it (`orca` is also GNOME's screen
  reader). A `[solvation]` table uses ORCA's CPCM. Default level wB97X-D3BJ/def2-TZVP with RIJCOSX. ORCA is
  licensed, so it is not in the public image.

- **The explorer's kinetics count mirror images** (`discovery expand` and `refine-energies`,
  `--mirror-images/--no-mirror-images`, on by default; `mepd/discovery/mirror.py`). A chiral transition state
  has a twin of the same energy that the explorer finds by chance or not at all. Now every chiral TS whose
  twin is not in the network gets one, between the mirror images of its ends: a second channel when both ends
  are achiral, else a route to the enantiomer, which joins the kinetics as a species if it was not found. A
  chiral conformer of an achiral molecule gets -RT ln 2. On Cp + methyl acrylate (F0007) the endo:exo ratio
  stays 75:25 with DFT, but the enantiomers come out racemic (they were 88:12) and conversion goes from
  49% to 74%. `summary.json` and `refined_energies.json` list what was added (`mirror_images`).

- **A cut-off exploration resumes** (`discovery expand --resume`): the whole exploration is saved in
  `expand_state.pkl` at every stage of a round, and as each pair finishes while connecting; a run stopped by a
  time limit or a crash carries on from there, and only the path searches of the pairs it had not finished run
  again. Each step's finished channel sampling is kept too. `--rounds` can be raised to grow a finished network.

- **The explorer steers on a higher level's single points** (`discovery expand --steer-energies PROFILE`;
  by default the `--refine-energies` profile): the kinetics that decide which species are expanded, and which
  steps get channel sampling, use G = G_explorer + (E_high - E_low) on every species and TS they treat. Each
  geometry is computed once and kept in `steer_single_points/`. The barrier cutoff's reach stays at the
  explorer's level. An ML potential on the GPU (`engine_name = "fairchem"`, e.g. UMA with `device = "cuda"`)
  steers from one process of its own, which loads the model once, so the explorer's other workers still fork
  (CUDA does not survive a fork). On the Suzuki oxidative-addition pilot (89 atoms), UMA steering plus DFT
  refinement gives the same major product as DFT steering, with no DFT during the exploration.

- **Higher-level energies for an explored network** (`mepd discovery refine-energies RUN_DIR`, `discovery
  expand --refine-energies PROFILE [--refine-energies-mode single-point|reoptimize]`): the species and open
  steps the explorer's free-energy kinetics use get single points on the explorer's geometries, or are
  re-minimized / have their TS re-found with an IRC check; the kinetics are rerun at both levels
  (`refined_energies.json`, geometries and RMSDs under `refined/`). Every result is kept as it finishes and a
  rerun picks up from what was kept at the same level of theory.
- **`mepd qmmm reactor`**: the nanoreactor with QM/MM forces over several trajectories, one process per seed
  (`--seeds`, `--workers`). The QM region runs hot inside its protein or solvent, which stays near room
  temperature. Products are whole systems, pooled over seeds (one per distinct QM bond graph), for
  `mepd discovery expand --products`. The MD runs the QM level at `--etemp` (3000 K, as the vacuum
  nanoreactor). Network expansion's embedded nanoreactor takes `n_seeds` and `electronic_temperature_k`.
- **Protein protonation states by hand**: `mepd qmmm protein-sites --protonation "A:ASP103=ASH"` (ASH, GLH,
  LYN, HID, HIE, HIP, CYX) instead of the pH, e.g. a buried catalytic acid.
- **Every docked orientation at a site**: sites.json lists each site's distinct poses (`poses`: more than 2 Å
  RMSD apart), and `mepd qmmm protein-build --pose k` builds one. A molecule that looks alike from both ends
  docks either way round in one pocket; before, only the best Vina score was kept, which for
  androstenedione in ketosteroid isomerase (1OH0) was the pose turned end to end from the crystal's.
- **`mepd channels --max-path-searches N`**: a cap on path searches (each pair's first search and every piece a
  split adds, counted in pair order) instead of a wall-clock budget. Past it, no pair starts and no search is
  split further, as with `--search-budget` (pieces already queued still run once), but the same inputs stop at
  the same search on any machine (with one pair at a time), so a search is reproducible for a given seed: two
  runs of a Transition1x-TMC search capped at 8 wrote byte-identical paths (11 searches each). Leaves cut by it have status
  `path_search_budget`; `stats.json` records `path_searches` and `max_path_searches_reached`.
- **Transition-state conformers: `mepd conformers ts.xyz --ts [--freeze 0-12,3-11]`, and Conformers on a TS in
  the web app.** CREST samples the TS with its reacting core held at the TS distances (xtb `$constrain`,
  `CrestInputs.constrain_pairs`, force constant 1), and each kept conformer is TS-optimized with the frequency
  check, so the lowest TS of a reaction can be found. The core defaults to the pairs the imaginary mode
  stretches most (`mepd.conformers.ts_reactive_core`). CREST's topology checks are off for this (partial bonds
  count as topology), so mepd drops a conformer whose held distances moved or whose other bonds changed. CREST
  now samples in the profile's ALPB/GBSA solvent. In the web app the sampler defaults to Automatic: RDKit for a
  minimum, CREST for a transition state. Manual page: /manual/ts-conformers. (#15)
- **Comparing species without metal-ligand contacts** (`metal_ligand_contacts=False` on `compare_structures`,
  `same_molecule` and `connects`). Bonds to transition metals, lanthanides and actinides are left out of the
  bond graphs and the stereochemistry, so a change of coordination alone (a ligand binding through another
  atom, or coming off the metal) is not another species; `Comparison.metal_ligand_changed` records it. Off by
  default: every command still compares all bonds. Following the treatment of dative metal-ligand contacts as
  zero-order bonds, kept apart from covalent bond changes, in Z. Li, H.-H. Hsu, B. M. Savoie, "Finding the
  Roads Less Calculated in Organometallics with Automated Transition State Searches", ChemRxiv (2026),
  doi:10.26434/chemrxiv.15006374/v1 (preprint). In the Transition1x-TMC screen, a quarter of the reaction
  ends whose bond graphs differed from the dataset's differed only in metal-ligand contacts.
- **`mepd run --recursive/--parallel --max-depth N --search-budget SECONDS`.** Caps for a recursive MSMEP that
  keeps splitting (59 nanoreactor pairs: 14 still recursing after 4 h, median 14 min). Past the depth, a path
  is converged and kept as one step; past the budget, no search is split further. Either way `--use-tsopt` and
  `--irc` run on what was found. These are the profile's `recursive_split_max_depth` and `mepd channels`'s
  `--search-budget`, now on `mepd run` too. (#13)


- **xtb (GFN2/GFN1) as a QM level retries a failed SCC** with `--etemp 1000`, more iterations, then
  `--etemp 5000` (as the solvation correction does), and says so in the log; `etemp` sets a fixed
  electronic temperature instead.

- **`mepd.minimize`, `mepd.frequencies`, `mepd.compare_structures`** (public API): a frequency-checked minimum
  that escapes saddles along their imaginary mode; harmonic frequencies and modes; a structure comparison that
  says why (`Comparison.reason`) and whether stereochemistry could be decided. `mepd.WrongStationaryPointError`.

- **Fragment orbitals** (`mepd/fragment_orbitals.py`, `POST /api/fragment-orbitals`, Orbitals › Fragments).
  The geometry is cut into its molecules (bonding of a path's first frame, so a TS keeps its reactants;
  charges and spins from Lewis structures). Each molecule gets its own single point where it sits. For every
  donor → acceptor pair, the bar shows the overlap |⟨occupied|empty⟩| and the gap of their frontier levels,
  the direction with the smaller HOMO→LUMO gap first (within it, the levels with the largest S²/ΔE), and draws both orbitals together (donor dark, acceptor pale, in phase). Overlaps
  are analytic (Obara–Saika over the molden basis; every orbital checks orthonormal to 1e-10 for g-xTB,
  GFN2-xTB and TeraChem). Degenerate levels count as one level, so hydroxide attacking CH₃Cl gives from
  its σ lone pair (HOMO−2), not its π pair. A path shows |S| frame by frame
  (`/api/fragment-orbitals/profile`). The tooltip gives the whole system's HOMO / LUMO as fragment
  orbitals. Suprafacial [2+2] HOMO→LUMO overlap comes out exactly 0, and Diels–Alder's does not.
  Paths behave like the whole system's orbitals. Each result is kept on disk
  (`<workspace>/orbitals/fragments/`, newest 500 MB, `mepd/web/fragment_store.py`), and the profile request
  builds every frame. The viewer loads frames ahead in playing order, with the same orbitals chosen at every
  frame. A frame's surfaces stay until the next frame's arrive, and the phase is carried from frame to frame.
  On a 65-frame IRC (GFN2), every frame was ready 4.5 s after opening, and playback always drew each frame's
  own surfaces. The bar reads "Electrons from [molecule, filled level] into [molecule, empty level] ·
  overlap · gap"; molecules go by formula and charge (Br⁻), degenerate levels say "3-fold", and any number
  of molecules is offered.
  Radicals' singly occupied levels (SOMOs) are offered on both sides, so two radicals' bond shows as
  "Pairs X SOMO with Y SOMO". In ethanol → C₂H₅O• + H• the SOMO–SOMO overlap is 0.43 → 0.17 → 0.04 along
  the IRC; before, only filled → empty pairs (≤ 0.016 at the IRC midpoint) were offered.
  The bar says which geometry the molecules were cut from ("cut at path start", "cut at path end", "cut
  here"), and warns "⚠ bonded at this frame" where the frame shown does not split into the same molecules:
  there the orbitals are of pieces with broken bonds, each computed alone, not of molecules that exist at
  that frame. When both ends of a path hold more than one molecule (A + B → C + D), the note is a menu:
  "cut at path end" follows the products' molecules instead of the reactants'. With three or more
  molecules, **group molecules** assigns each a letter: molecules with the same letter are computed together
  as one fragment (ammonia | a water dimer), with any two groups compared in the menus. In Design the
  molecules are as drawn (its bonds and formal charges), so a placed ion is its own fragment however close it
  sits: Mg²⁺, Li⁺ or Na⁺ next to water were merged with it ("H₂MgO") by the distance rule and never got orbitals
  of their own. A bare cation (no electrons left) is an acceptor only, and the default levels are now the
  frontier-most pair that overlaps at least half as well as the best one (water's σ lone pair → Mg²⁺ 3s, not its
  3p set).
- **Orbitals come from the calculation itself.** Every SCF a calculation runs with g-xTB / GFN2-xTB or
  TeraChem keeps its orbitals (molden) in the job's `orbitals/` folder (the newest 400; `--molden` costs
  g-xTB ~2 ms a call). The viewer reads the orbitals of the geometry it shows from there, so a TS
  optimization's frames show their orbitals without a new single point ("· this run" after the method);
  only a geometry no calculation has computed gets one. A running calculation's live view follows its
  frames by default, on a coarser grid (~0.1 s a frame to build; 0.12-0.2 s per frame in the browser
  while a search ran), and the next frames are built in the background. The grid evaluation is ~2x faster.
- **Orbitals from TeraChem.** In a session whose level of theory is TeraChem, the HOMO / LUMO come
  from a TeraChem single point with the profile's method, basis and keywords (TeraChem's own molden
  file), not from xtb. The bar now names where the orbitals come from (e.g. "TeraChem b3lyp/6-31gs",
  "g-xTB"). TeraChem's molden (no `Sym=` lines, normalized primitives) is read with its own conventions;
  every orbital checked integrates to 1. Not in the demo.
- **Frontier orbitals (HOMO / LUMO).** An "Orbitals" button under the 3D view of a structure (Explore's
  inspector, a reaction's ends and TS), a calculation's paths and live optimizations, and in Design draws
  the HOMO or LUMO as a wireframe isosurface (+ lobe blue, − lobe red) enclosing 85 % of its density
  (any share in "% density"; remembered per browser), with both energies, the gap, and the atoms the shown
  orbital sits on. On a path, "follow" recomputes them for each frame shown, e.g. a TS optimization as it
  runs; Design recomputes after each edit. They come from a g-xTB single point when the session's level is
  g-xTB, else GFN2-xTB (`xtb --molden`), evaluated on a grid in `mepd.orbitals` (every orbital checked to
  integrate to 1; the two programs scale Cartesian d functions differently). `POST /api/orbitals`.
- **Interactive reactor: a piston.** A Piston switch squeezes the wall in and out again and again, as the
  nanoreactor does (by default every 1 ps: open 75 % of the cycle, then in to 70 % of the Wall radius over
  100 fs). "cycle" opens the period, how far in and how long open; the Wall slider stays the open radius.
  The `piston` sandbox command takes `value`, `period_ps`, `compress` and `duty`.
- **Interactive reactor: Collide.** One button pulls two molecules into each other for a moment (what dragging an
  atom does by hand), and "keep going" repeats it every few seconds. It is on by default until you have caught a
  first reaction: left alone, the reactor rarely made any (glycine, 3 Å wall, 2000 K: none in 6.5 ps). With it,
  formaldehyde + water made 3 reactions in 20 s.
- **Web UI: finding what was just added.** The sidebar has a Structures | Reactions switch; Reactions lists
  every Explore arrow, newest first, with both ends drawn and its barrier. Structures and reactions a
  calculation added since you last looked carry a blue dot in the lists and a soft glow in the graph until
  selected; "N new" shows only those, and "Mark seen" clears them (per workspace, per browser). Clicking a
  structure or a reaction in the list centres and zooms the graph on it and pulses it (it used to need a
  double-click). A finished calculation's toast has "Show in Explore".

- **A public Python API** ([docs/python-api.md](docs/python-api.md)), so workflows are scripts on `mepd`
  instead of on private helpers: `mepd.load`, `read_frames`, `from_smiles`, `write_xyz`; `mepd.engine(name,
  **options)`, `engine_from_profile`, `set_threads`; `mepd.energies`, `optimize`, `find_ts`, `irc`,
  `interpolate`, `barrier_kcal`; `mepd.same_molecule` (mepd's one "same species" test) and `mepd.connects`
  (which sides of an IRC match, in either direction); `mepd.units`; errors `mepd.UnsupportedOperation` and
  `mepd.ConvergenceError`. They take structures and an engine, return results, raise instead of returning
  None, and neither print nor write files. The command line now calls them for loading structures and for
  TS optimization + IRC.
- **Channel search from Python**: `mepd.channels(start, end, output=..., profile=..., **options)` runs the
  search `mepd channels` runs and returns a `ChannelsResult` (direct, multistep and off-target channels, each
  with its TS/IRC steps, plus the conformer pools searched); `mepd.read_channels(folder)` reads an earlier
  run's folder the same way. The search itself moved from the command into `mepd/channel_search.py`
  (`ChannelsOptions` holds its settings, same names and defaults as the options); the command is now a thin
  wrapper, with unchanged options, output and folders.
- **The channel search and the shared run steps log instead of printing** (loggers `mepd.channel_search`,
  `mepd.cli_common`; problems at warning level), so `mepd.channels` from Python is quiet unless logging is
  set up. The commands print the same lines as before. Path searches' step-by-step progress still prints.

- **A guided first run in the web UI** (`Welcome.js`, `quests.js`). An empty session opens on a first screen:
  choose a ready-made molecule (glycine, ethanol, formaldehyde, HCN) or build one in Design, put it in the
  interactive reactor, catch a reaction. A step bar (Molecule › Reactor › Reaction › Barrier › Explore) follows
  you. Stop & analyze opens a plain-words **What happened** page (`ReactorStory.js`): one card per reaction,
  its barrier search, and forward and reverse barriers as separate arrows. The tabs and tools then unlock as
  they are used, shown as icon tiles under **Your tools** (the mepd logo opens it). **I know mepd: show
  everything** (or Settings › Show everything) unlocks every tab and tool at once.
- **Edit in Design from an edge**: a selected edge (or reaction arrow) opens in Design as a reaction, its start
  as the reactant and its end as the product, in the conformers saved on the edge, atoms matched as for an xyz
  reaction (`POST /api/design/load-edge`).
- **Products: a new reaction by clicking** (`NewReaction.js`). On a selected molecule (or in Analyze ›
  New reaction), what it can become appears at once as product tiles (bond rules, simplest first); click the
  ones to try and add them as reactions, each with its Find TS. Add a partner molecule, pick products from the
  graph, or draw one in Design. Products already in the graph, or already a reaction, are marked.
- **"?" on every implementation choice**: click it next to an operation, a form field, a Settings field or a
  Kinetics option for what it changes, how mepd does it and with which program, the default, what could stand
  in (and where to switch it, or where it would plug in), caveats, the code and command behind it, and a link
  to what to cite (`static/explain.json`, `Why.js`). Nothing shows until it is clicked.
- References: the quasi-RRHO and single-point-Hessian citations behind Kinetics › free energies.
- References: the recursive autosplitting paper (J. D. Estrada Pabón, M. Stöhr, D. Hait, T. J. Martínez,
  ChemRxiv 2026) in References › Path search, linked from the splitting options' "?".

- **Run provenance**: every `mepd` command given `--output` (so every web job) writes `provenance.json` there,
  or `<file>.provenance.json` for a file output. It records the command line, the profile text and level key,
  mepd's version and git commit/dirty state, external binaries with sha256 (xtb, gxtb-xtb, crest, gsm and any
  the profile names), library versions, host, timing and exit code. `MEPD_NO_PROVENANCE=1` turns it off.
  Study scripts can call `mepd.provenance.run_manifest` directly. This is what makes results publishable as
  findings with captured, rather than reconstructed, provenance.
- **Stop & analyze** for Find TS, Reaction channels and Sample more paths: next to Cancel on a running search.
  Each running path search (NEB, FSM, FSM-TS, GSM, MLP-GI) ends at its next step with the path it has, no new
  search starts and none is split further; then TS optimization, IRC and channel classification run on those
  paths and the run finishes as done, marked as stopped early. Cancel still discards the run.
  From a shell: run with `MEPD_STOP_FILE=<file>` and create that file (`mepd/search_control.py`).
  Also for the **Nanoreactor** and its Run longer: the MD ends where it is (xtb is stopped mid-segment, its
  frames kept), then events, species and reactions come from the trajectory so far; the result says where it
  stopped, and Run longer continues from there.
- **Export a whole workspace** (Analyze › Reactions › Export all; `GET /api/workspace/export`). Covers every
  reaction Analyze lists, with every channel found for each. Two files:
  - `report (.html)`: one self-contained page. An index of the reactions (lowest barrier, ΔE, channels, level;
    filter and sort) opens each reaction's own page: energy diagram, every channel's TS and IRC in 3D.
    One copy of 3Dmol.js serves all pages; it opens offline and has the CSV in it.
  - `data (.csv)`: one row per elementary step of every channel, and one row for a reaction with none. Fixed
    columns with units in their names (`workspace_export.CSV_COLUMNS`): SMILES, charge and multiplicity,
    channel and step barriers, energies in Hartree, level of theory, and the TS and both step ends as an
    element list and flat Angstrom coordinates in one atom order.
- **Network variants** (`mepd/network_variants.py`, `mepd/web/variants.py`, `mepd variant`). Edit a species in
  Design (hydrogens for groups, element or charge swaps), then **Apply to network**. The edit is carried
  through every reaction the species and its products take part in, then each one is recomputed. The result
  is a variant of the network, kept next to the parent in the same workspace.
  - Atoms are matched by graph isomorphism of each species onto each reaction's end geometries, all
    automorphisms included. Placements that differ in the reaction (regio- and diastereomers) become separate
    reactions; mirror images count as one. A wrong stereoisomer of the edited species is never produced.
  - A reaction's frames come from the TS kinetics uses (that job's IRC through it). Otherwise they come from
    the edge's pinned ends; SLAPMapper renumbers an end whose order does not fit the start.
  - A step in which an edited hydrogen takes part is `blocked`. Reactions without an edited species are shared.
  - Of equivalent placements on a molecule that does not react (which methyl of NMe4+ gets an OH), the one
    nearest the reacting atoms is used. Of two parent records of one step, the variant starts from the one
    with a TS (the lowest).
  - Edits stack: Apply to network from a species opened while Explore shows a variant builds a variant on top
    of it (e.g. choline for NMe4+, then iodide for bromide), carried through that variant's re-optimized
    reactions and compared with it.
  - Edits are made on one molecule. A design opened from a complex offers buttons to open each of its
    molecules instead.
  - Each variant reaction gets a fast estimate first: only the new atoms are relaxed, then single points, and
    the barrier shift is applied to the parent's TS. It is then re-optimized: both ends are minimized, the TS
    is optimized from the substituted one, and its IRC must connect the substituted ends. If that fails, the
    parent's own path search runs on the variant's ends.
  - Kinetics has a network picker (parent or a variant) and **compare with parent**: the same mixture, with
    end amounts and per-step barriers side by side. Explore has a network picker; the records a variant
    replaces are faded.
- **Container image of the full web app** (`Dockerfile`, `.dockerignore`,
  `deploy/docker/`). `docker build -t mepd .` builds one image with:
  - mepd and every `web` extra, from `uv.lock`;
  - g-xTB 2.0.1 (release build, SHA-256 checked);
  - xtb 6.7.1, CREST 3.0.2, Packmol 20.15.3 and Psi4 1.11 from conda-forge, via micromamba;
  - molecularGSM built from source with its ASE backend, against MKL;
  - the retrosynthesis data and an AiZynthFinder 4.4.1 environment;
  - AIMNet2 and ANI-2x weights, and ReactionT5's models in a layer of their own that doesn't depend on `uv.lock`;
  - FAIR-Chem UMA `uma-s-1p2p1` (uma-s-1.2.1), in a layer of its own that doesn't depend on `uv.lock`: it is
    downloaded with `huggingface_hub` alone, so a dependency change neither downloads nor pushes it again.

  UMA is gated on Hugging Face. A build needs a token from an approved account, as a build secret
  (`--secret id=hf_token,env=HF_TOKEN`); it is never stored in the image. A build without one fails with
  instructions, unless it opts out with `--build-arg FAIRCHEM_MODELS=`. The image check loads each baked
  model with Hugging Face offline. The image includes a C compiler because Triton, which runs UMA on the
  GPU, compiles a helper on first use.

  The base image is Ubuntu 26.04. Every program and data set is checked when the image is built
  (`mepd-entrypoint check`), as the user the app runs as. See `deploy/docker/README.md`.
- **Image entrypoint** (`deploy/docker/entrypoint.sh`): `serve` runs the web app in `demo` mode (shared
  password, a private workspace per visitor) or `full` mode (`MEPD_MODE`). `check` verifies the image. Any
  other argument runs as a command.
- **Data mirror for the retrosynthesis files** at `https://public.atomsforhumanity.org/mepd/retro/`:
  - `deploy/docker/retro-data.txt` pins each file's SHA-256 and upstream URL. The checksums were verified
    against Zenodo's and figshare's published MD5s.
  - `deploy/docker/fetch_data.py` fetches from the mirror, falls back to Zenodo/figshare, and accepts only
    matching checksums. It also lays out the mirror directory. Builds no longer wait 30–45 minutes on Zenodo.
- **Pinned AiZynthFinder environment** (`deploy/docker/aizynth-constraints.txt`). It is taken from a working
  install, because an unpinned one breaks as its dependencies move (see Fixed).
- **Prebuilt retrosynthesis stock indexes in the image.** These are the 80 MB sorted ZINC InChIKey array and
  the PaRoutes InChIKeys, which mepd would otherwise build on first use after every container restart. The
  ZINC stock now loads in 0.1 s.
- **Kubernetes manifest for the beta** (`deploy/k8s/mepd-demo.yaml`, `deploy/k8s/README.md`). It runs demo
  mode on afh-c04 as a single replica. A new version rolls out without downtime: the old pod serves until
  the new one is ready. The pod reserves little (2 cores, 8 GB, and the GPU seen through
  `NVIDIA_VISIBLE_DEVICES=all` rather than requested), yet can use the whole node. State and scratch
  live on the node's data disk (`/nvme1/mepd`), and an Ingress serves `mepd.atomsforhumanity.org`. The pod
  sets two things the first deploy needed:
  - `runtimeClassName: nvidia`: without it the GPU was assigned but never reached the container.
  - `enableServiceLinks: false`: Kubernetes' `MEPD_PORT` for the Service `mepd` overrode the server's
    port, and the server would not start.
- **Demo limits are configurable from the environment.** Any number in `DemoPolicy` (`mepd/web/demo.py`) can
  be overridden as `MEPD_DEMO_<FIELD>`, e.g. `MEPD_DEMO_GLOBAL_CONCURRENCY=64` to run 64 jobs at once across
  all testers instead of 4. Invalid values stop `mepd web --demo` at start-up with a message.
- **Continuous deployment** (`.github/workflows/build-deploy.yml`, set up in `deploy/ci/README.md`).
  - **On a push to `main`:** build `ghcr.io/atomsforhumanity/mepd:main-<run>-<sha>`, test it inside the
    image (a failed test is rerun once, alone), push it, deploy it to the beta cluster, and check the public
    site. It rolls back automatically if the new version doesn't become ready.
  - **On a tag `v1.2.3`:** publish image `1.2.3`. "Run workflow" with a tag redeploys or rolls back to it.
  - It runs on a self-hosted runner on afh-services (a warm build cache, room for the image, the cluster on
    the LAN), and deploys with k3s's `kubectl` and the cluster's kubeconfig on that node.
  - `deploy/k8s` is now applied with kustomize (`kustomization.yaml` carries the image tag, which CI sets).
- **`uv.lock` is committed.** The build uses `uv sync --locked`, so a `pyproject.toml` change without an
  updated lock fails instead of building untested versions.
- **This changelog.**
- **FSM-TS path method** (`mepd/pathminimizers/fsm_ts.py`). The freezing string method grows the path,
  its highest image is optimized to a TS, and a pseudo-IRC (one Hessian, a push both ways along the imaginary
  mode, two minimizations) decides whether the pair is one elementary step. If it is, the path ends as
  [reactant, TS, product], so `--use-tsopt`, channels and the web start from that TS; a new species splits the
  pair there. A TS that isn't one, doesn't converge, or doesn't connect is discarded and the pair is searched
  again with NEB.

### Changed

- **The proposal MD (reactor, collide, the interactive Reactor) runs on axtb instead of tblite,** with the method an
  option: `md_method` = `"gfn2"` (default; GFN2-xTB in tblite's conventions, tblite's energies to ~1e-10 Eh),
  `"gxtb-v2.0.1"` (g-xTB, the program's conventions) or `"uma"` (fairchem uma-s-1p2; with several trajectories
  at once their steps go to one model server, batched on the GPU). One calculator per trajectory process, one
  thread; an SCF that fails is retried at 6000 K, then 1000 K Fermi smearing (g-xTB at 3000 K oscillates for some
  torn geometries, e.g. CO + OH + H). GFN2-xTB on axtb gives tblite's trajectories statistically (HCOOH at
  2200 K, 96 trajectories each: CO + H2O in 14% vs 15%, CO2 + H2 in 75% vs 75%; F0007, 48 each: endo 6 vs 6,
  exo 2 vs 1) at ~2x the speed: a batch of 32 trajectories of 5 ps at 32 workers (AFH node) takes 67 s instead of
  136 s for F0007, 53 s instead of 115 s for (HCOOH)4, 9 s instead of 17 s for methyl formate, 3 s instead of 10 s
  for HCOOH. g-xTB MD costs 451, 41 and 17 s there and proposes no more (F0007 exo in 0 of 64 trajectories).
  UMA MD, 32 trajectories per GPU through the model server: ~1000 s per batch for F0007 and (HCOOH)4 (16-18x
  GFN2 on axtb), stable, F0007 exo in 0 of 64. Each reactor batch's log line names the method (`reactor: batch 1 (MD: gfn2 on
  axtb): ...`).

- **g-xTB minimizations, TS searches and IRCs use qcopt by default** (`GXTBCalculator.DEFAULT_MINIMIZER` and
  `DEFAULT_TS_OPTIMIZER`), for the numbers under Added. `minimizer = "sella"` and `ts_optimizer = "sella"` restore
  Sella. Without qcopt installed (Python 3.10, or neither the `gxtb` nor the `ase` extra), g-xTB optimizations stop
  with an error that says to install it or choose Sella.

- **The qc\* packages are locked at their current versions on Python 3.11 and later**: qcdata 0.23.1, qccompute
  0.22.0, qccodec 0.21.0, qcinf 0.5.1 and qcref 0.5.1 (qcopt needs qcdata 0.23.1). qccompute no longer has a
  `qcengine` extra, so qcengine and qcelemental are no longer installed; mepd imports neither.
- **The Python API docs said g-xTB minimizations use Sella with g-xTB's exact Hessian.** Sella 2.6.0's minimizer
  ignores `hessian_function` unless `hessian_every` is set (its defaults for minima have `eig=False`), so it uses its
  own estimate; the docs now say so.

- **Collide prefers no molecule when it picks two to collide,** in both the reactor generator
  (`reactor_generator.collision_pair`) and the interactive Reactor's automatic Collide (`Sandbox.js collisionPair`).
  It used to avoid pairing two waters: water was never the first partner when there was another molecule, and a
  non-water second partner was preferred 60% of the time. That was a rule about one species, so it's gone (user,
  2026-11-05). Any two molecules are now equally likely. Generator trajectories of seeds with several molecules
  change, since one random draw fewer is used per pick.

- **Collide and the reactor push whole molecules into each other; the [4+2] double pulls are gone.** Between two
  molecules a pull no longer drags one atom of A onto one atom of B: the capped force along the line between two
  atoms, one of each (collide: every such pair, H included; the reactor: a random heavy atom of each), acts on each
  whole molecule, spread over its atoms by mass (`langevin.pull_pairs` with `(i, j, A, B)`). The two atoms only set
  the direction: until they are within 2 x cap / `k` (1.9 A at the default `k`) the force is the cap (95 kcal/mol/A),
  a constant push, and which atoms meet is up to the orientation and the dynamics. Within one molecule the atom pull
  stays (formic acid without pulls: no reaction in 48 trajectories of 5 ps at 2200 K).
  `collide_generator.cycloaddition_moves`, a reaction-class template, is removed. `LangevinMD.step` adds the bias
  outside its SCF retry, so a pull that raises is not retried as an SCF failure (a test checks that pushes between
  molecules lose no step of a reactor trajectory). Measured with 300 fs pulls unless said; cyclopentadiene + methyl
  acrylate (F0007), GFN2-xTB:
  - one collision at 1000 K: endo and exo adducts each in 3% of collisions (8% and 6% with 600 fs pulls). Pushing
    the two centres of mass together instead sends every encounter at the acrylate's ester: endo 8, exo 1 in 288
    collisions, the hetero-Diels-Alder on C=O in a quarter.
  - collide generator (96 collisions, 1000 K): both adducts proposed in 4 of 10 runs (9 of 10 with `pull_fs=600`).
  - reactor (5 ps trajectories): the Diels-Alder adduct is now the seed's most frequent first reaction; endo in 21%
    and exo in 6% of trajectories at 1000 K, 14% and 3% at 1500 K, 13% and 0% at 2200 K (before: 2 adducts in 72
    trajectories of 10 ps at 1200-2200 K, both exo).
  - Formic acid: pulls within one molecule are unchanged, but once a molecule has come apart (a reaction's products,
    or a hot H briefly beyond bonding distance) its pieces are pushed together as wholes too, so a monomer's
    trajectory matches the old one only until then (seed 7 at 2200 K: up to 0.62 ps). Monomer, CO + H2O: in 24% of
    trajectories at 2200 K (before 19%), 3% at 1500 K (before 9%; most of it came from pulling the H2 of CO2 + H2
    back onto CO2). (HCOOH)4 at 2200 K: 3.1 events per 5 ps instead of 4.6; CO + H2O proposed from 16 trajectories in
    84% of resamplings (before 100%), from 32 in 98%; the seed's reactions now nearly converge (10% seen once, before
    ~30%). Cost per trajectory unchanged.
- **Explorer, async: the queue refines the steps the flux runs through first.** Channel sampling of a step and
  the TS searches of its conformer pairs wait in order of the height above the seed of the step's lowest TS so
  far -- with none yet (its single TS failed or belongs to another step), of the higher of its two species, which
  no TS between them can lie below -- asked each time the queue orders its jobs
  (`HorizontalConnector.submit/add_channel(..., priority=)`, a number or a function); proposals of species after
  the seed wait behind them (rank 3, with path-search pieces). In the F0007 baseline the seed's 35-42 channel jobs were queued with its proposals, before any of
  their TSs existed, and ran in species order: the endo and exo ones waited 4-12 minutes; and in 9 of 10 runs
  the reactor for the most populated product then took all 32 workers for the budget's last 6-13 minutes,
  while the TS searches of 213-396 conformer pairs never ran.

- **Reactor generator: products the access cutoff can't reach don't hold up its convergence.** With `--steer access`,
  the explorer passes the reactor what is left of the access cutoff above the species it expands; a product whose
  quenched GFN2-xTB energy is further above that species (a step to it can't be lower than its reaction energy) is
  still proposed but not counted by Good-Turing. No new option. (HCOOH)4 at 2200 K, 64 trajectories of 5 ps,
  cutoff 87.9 kcal/mol: 8 of 70 reactions of the seed fall above it, and products seen once among those counted
  drop from 29% to 19% -- still above 5%, as the low-lying tail is real (ring acetals, glyoxylic acid, ...). The
  monomer has none above it: unchanged (converges after a median 28 trajectories).

- **The reactor generator runs at 2200 K by default** (was 800 K; `reactor_generator.OPTIONS`, the web form's
  "MD temperature"). Of the temperatures measured, 2200 K with 5 ps trajectories was the fastest to propose both
  HCOOH channels (CO + H2O and CO2 + H2) reliably, from the monomer and the (HCOOH)4 cluster (98-100% of runs).
  At 1800 K CO + H2O was missing from 12-16% of runs.

- **mepd.afh.org allows 300 atoms per structure** (`MEPD_DEMO_MAX_ATOMS`, was 150; also the QM region's
  cap). To be lowered again if larger jobs crowd the node.
- **`mepd qmmm protein-build` writes an FSM-TS profile in a caged environment** (`path_min_method = "FSM-TS"`,
  `qmmm_environment = "cage"`, NEB fallback), not NEB with the shell relaxed. In a relaxed shell the TS
  search can end on an environment saddle (ketosteroid isomerase: a Tyr57 OH rotation, both IRC ends the
  same species). Caged FSM-TS gave all three KSI steps' TSs with connecting IRCs, each in under 25 min.
  Solvent profiles keep NEB.
- **IRCs stop at 0.01 eV/Å by default, up to 3000 steps per direction** (Sella; was 0.1 and 1000), and the
  geomeTRIC IRC at the same largest force (its own default is about 0.023 eV/Å). At 0.1 an IRC can stop on a
  shoulder well above the minimum, and minimizing from there can slide into another isomer: in a
  Transition1x-TMC reaction (TMC_20796_Pt), the proton of a Pt-bound HCl moved to the chloride trans to the
  alkyl chloride, 13.9 kcal/mol lower, which the bond-graph comparison could not see; at 0.01 the IRC itself
  reaches that minimum. Pass `fmax` (and `steps`) in the IRC keywords for the old behaviour.
- **The demo moves to mepd.afh.org.** The Ingress serves only `mepd.afh.org`; Cloudflare redirects
  `mepd.atomsforhumanity.org` there. The deploy now checks `https://mepd.afh.org/login`.
  The retrosynthesis data mirror is now `https://public.afh.org/mepd/retro/` (the image's `DATA_MIRROR`).

- **Deleting molecules says which complexes go with them.** Explore draws a complex as its molecules, so a
  complex is removed with any of them (as before). The delete confirmation (Explore selection and the
  Inspector) now names those complexes. (#14)

- **`thermo.qrrho(ts=True)` says when it could not leave out the reaction coordinate.** A Hessian at another
  level than the TS (GFN2-xTB at a g-xTB TS) often has no negative mode; the soft mode then stayed in silently
  and G(TS) came out too low. The result now has `ts_mode_dropped` and a `warning`, `ts_mode=` names the mode
  to leave out, and Kinetics' free energies list such TSs in their warnings. (#12)
- **One Langevin integrator for the Reactor, collide and the reactor generator** (`mepd/discovery/langevin.py`).
  The interactive Reactor's MD loop, each collision of the collide generator and the reactor generator's
  trajectories had their own copy of the GFN2-xTB (tblite) BAOAB loop, wall and capped pulls; they now share
  `LangevinMD`. A collision whose SCF fails is stepped back and continued as in the Reactor, instead of
  failing.
- **Explorer**: the connect queue (single TS optimizations, path-search pieces, leaf TSs) runs its jobs in
  worker processes, not threads of one process, which held it to about five busy cores whatever `--workers`
  was. Species proposed at once (collide, nanoreactor) share `--workers` instead of each taking all of them.

- **Explorer**: a path piece whose TS search fails, or whose TS belongs to another motion by its IRC, keeps its
  path's highest image as an upper-bound barrier (`ts_kind = "path_peak"`), so a barrierless association no
  longer cuts the seed off the network; such pairs get channel sampling, and the explorer's channel searches
  sample every conformer pair of every mechanism by default.
- **Psi4**: a `[solvation]` table uses Psi4's own PCM instead of xTB solvation on top; Hessians are central
  differences of gradients, kept per geometry.

- **Transition states, minima and IRCs are checked, not assumed** (KAIST 500 benchmark on g-xTB, 2026-10-19).
  Defaults everywhere mepd optimizes, including `channels`, `ts`, `run --use-tsopt`, the force, solvent and
  substituent commands and the web app:
  - Optimizations converge to a largest force of **0.001 eV/Å** (was 0.01). At 0.01, 14 of 500 g-xTB TSs had a
    spurious second imaginary mode, and 13 sat 1–34 kcal/mol above the saddle they belong to.
  - g-xTB TS searches start Sella from **g-xTB's own Hessian** instead of a gradient-based estimate (the estimate
    reached a different, 3–6 kcal/mol higher saddle in 4 of 500; exact: 500/500 first-order, 4.5 s median).
  - A converged TS must have **exactly one imaginary mode** (below −10 cm⁻¹, `mepd.IMAGINARY_CUTOFF_CM`), else
    `WrongStationaryPointError`. An optimization that runs out of steps **raises** (it used to return its last
    frame); `find_ts` first goes on from where it stopped (`continue_unconverged`, default 1).
  - **IRC ends are minimized** (`mepd.irc(..., minimize_ends=True)`): IRC ends sat ~1.9 kcal/mol (median) above
    their minima, and ~6% became another species when minimized. The path now runs minimum → TS → minimum.
  - g-xTB **minimizations** use Sella with the exact Hessian to 0.001 eV/Å (`GXTBCalculator.minimizer`;
    100% converged and 99.4% true minima on 1000 IRC ends; xtb's own optimizer, `minimizer="xtb"`, stops at
    ~0.05 eV/Å). Conformer minimizations are slower (seconds each, not under a second).
  - **Stereochemistry that cannot be compared is not a match**: `same_molecule`/`connects` used to pass when the
    stereo SMILES failed. RDKit decides; when it cannot assign bond orders, OpenBabel's stereo SMILES can confirm
    "same" (30 of 33 such cases); otherwise the side is reported as undetermined (`Match.undetermined`).
  - QM/MM (frozen atoms) TS searches and IRCs are unchanged: no frequency check, no end minimization.
  - Profiles get `[ts_inputs]` (`mepd.inputs.TSInputs`: fmax, maxiter, continue_unconverged, check_frequencies,
    imaginary_cutoff_cm, exact_hessian, hessian_every), also in the web profile form ("TS optimization").

- **Orbitals are data, the Orbitals button is a view choice.** Each open session keeps every structure's
  (and conformer's) HOMO / LUMO ready in `<workspace>/orbitals/` at the session's level, built on the
  full grid ahead of time: from the job that computed the geometry when there is one, else a single
  point (`mepd.web.orbital_store`; a background keeper, up to 6 a sweep, never evicted). The viewer
  loads them with the geometry (from the store in ~40-100 ms), and Orbitals only draws them; it is
  remembered for every view (on in one, on everywhere), and HOMO/LUMO and % density only change the
  drawing. Paths show the orbitals of the frame on screen; "follow" and "this one" are gone. CLI runs
  with `--output` keep their SCFs' orbitals in `<output>/orbitals`. Switching the session's level
  (e.g. to TeraChem) makes the keeper redo them at that level.
- **Interactive reactor: Collide also pulls two atoms of one molecule together** (3 or more bonds apart:
  a ring closing, an H moving across), about a third of the time and always once everything is one
  molecule, where it used to do nothing.
- **FSM-TS is the default path method** (`RunInputs.path_min_method`, `mepd init`, a new web session's
  default profile, the demo's starter profile): the cheapest in the path-method benchmark at about GSM's
  quality. Profiles that name a method keep it; existing workspaces keep their saved profiles. QM/MM
  profiles still default to NEB (FSM regrows its string by geodesic interpolation, slow for hundreds of
  solvent atoms).
- **Interactive reactor: "Find their barriers" sits under the reactions it acts on** (it was at the top
  of the page). The top keeps "Stop & analyze" only while there are no reactions yet.
- **Web UI: the first screen says what mepd does.** "Compute how molecules react", then one card per
  scale the tools are grouped by: Molecule (build one, find its stable shapes), Reaction (what it turns
  into and the energy each step takes, drawn as an energy profile) and Network (the steps connected, drawn
  as a small graph). Each card holds your step there (pick a molecule, put it in the reactor, open
  Explore), so what mepd does and how to try it are the same three steps.
- **Web UI: first results say what they are.** A TS search that found no transition state joining its ends
  is no longer shown as a barrier: Explore draws it as a grey "no TS" arrow (not green), the Calculations
  list and job pages say "No TS" / "No transition state found (path top ≈ x kcal/mol)", Analyze puts it
  under "No TS yet", and the reaction card's energy diagram leaves the TS out. A path top above 100 kcal/mol
  is called out as a search that likely went wrong. The TS results overview then shows the path itself, not
  another saddle's IRC (which drew a reaction that was not this one).
- **Web UI: one reaction count everywhere.** The sidebar's Reactions list now also lists reactions with no
  arrow in Explore (barrierless, unstable product, ...; a click opens them in Analyze), so it matches the
  reactor, Analyze and "Its reactions". While a reactor run is being read, the story page says "N so far".
- **Web UI: after the reactor, always a next step.** Story cards say each outcome in words ("Happens on
  contact: no barrier", "The product falls back when relaxed"), offer "Try in <solvent>" for reactions with
  no TS ends and "Sample more paths" when no TS was found; "See them in Explore" and "Run the reactor again"
  show even when no barrier was found. Explore opens after a first reaction, not a first barrier.
- **Web UI: tool ticks are earned.** Barrier needs a TS whose IRC joins the ends; Method is done by changing
  the level of theory or saving a profile, and Kinetics by opening it (opening their tabs no longer counts).
  Unlock toasts use the tools' short names ("New tools: Barrier · Explore").
- **Web UI: names and wording.** Ions and zwitterions of a named molecule are named after it ("protonated
  glycine", "deprotonated glycine"); the reactor's TS searches are titled with species names, not SMILES.
  Reactor: "keep colliding", "Save this frame", a running-mean temperature (the instantaneous one swings
  far around the setting), bigger reaction pictures that stay inside the panel, and a note on why it runs
  GFN2-xTB. Reaction card: "seen once in the reactor", "In the reactor", "Path top"; the relaxed-ends note
  moved into a tooltip. Analyze's "Shuttled" filter is "With a carrier". Names and equations are no longer
  in monospace. Design shows one instruction at a time and its minimize/TS/clean buttons only once there is
  an atom; Settings' intro is one plain sentence; "Optimize N more" reads "N not optimized · Optimize".

- **A first visit is quieter** (from a first-time-user review):
  - **Reactor:** reactions are drawn as molecules, not spelled as SMILES. H swaps between identical molecules are
    a one-line count, not entries. The list and the badge count the same thing. The status line is time and
    temperature (the rest on hover). One button leaves: "Find their barriers" (or "Stop & analyze"); Discard is a
    link and "Add frame to Explore" is "Keep this moment" among the controls. The step bar ticks Reaction once one
    is caught.
  - **The reactor's summary page** hides the run controls behind "⋯", and the command and the other tabs behind
    "All results". "Show everything" keeps the full page. A finished run you are looking at no longer pops a toast.
  - **Library rows:** "radical", "triplet" or the charge instead of "+0 / 2"; where a structure came from is in its
    tooltip, not on every row. The "shuttle" badge reads "carrier".
  - **Welcome, coming back:** the steps tick from the workspace too; "Your last reactor run" links to it; tools
    not found yet are one "+N to find" tile instead of a wall of "?"; the interactive reactor no longer counts as
    "Find new reactions". Calculations is a tab as soon as there is one.
  - **Explore:** labels grow as you zoom out, so they stay readable. The how-it-works panel is a picture key, a line
    each. On phones, Tree and Select all are off the toolbar, and the toolbar and tabs fade where they scroll on.
- **Structures a calculation finds have everyday names** instead of their SMILES, for about 120 small molecules,
  radicals and ions: hydroxyl, formyl, hydroxymethyl, formic acid, H atom, H2 and so on. A complex is named after its
  molecules. Names you typed are kept; existing structures still named by their SMILES are renamed when the
  workspace loads.
- **FSM-TS converges its TS optimization to 0.001 eV/Å** (was 0.01; new option `ts_fmax`). At 0.01 a soft mode
  (20–45 cm⁻¹) could still be unsettled, so a real TS read as a higher-order saddle and the pair fell back to GSM.
  All 6 such fallbacks in a 20-reaction KAIST run became first-order TSs at 0.001, 0.07–0.48 kcal/mol lower,
  with the reaction mode within 20%. The g-xTB Hessian was not the cause: its frequencies agree at every SCF
  accuracy and finite-difference step tried.

- **`mepd.irc` is now the IRC function**; the geomeTRIC IRC module it shadowed is `mepd.irc_geometric`.
  `GeometryOptimizationNotConvergedError` is also a `mepd.ConvergenceError`.

- **Faster NEB defaults.** The conjugate-gradient chain optimizer grows its step 1.5x (was 1.2x) after 3 correlated
  steps (`positive_steps_thre`, was 15), and the TS-region stop needs the barrier steady over 15 steps
  (`ts_converged_window`, was 50). On the 6 KAIST reactions where NEB spent longest, channels found the same
  lowest channel (within 1 kcal/mol) on all 6 with about 80k g-xTB calls instead of at least 208k. Faster step
  growth alone lost a channel; FIRE and L-BFGS found fewer (0/6, 2/6). Set the old values in
  `[optimizer_kwds]` / `[path_min_inputs]` to reproduce earlier NEB runs.
- **Geodesic interpolation ~2.5x faster, same paths**: the least-squares solve runs in a numba kernel that
  repeats scipy's trf/lsmr steps operation for operation, and the Jacobians are built vectorized. On set30
  every path is bit-identical; median call 0.39 → 0.16 s. `numba` is now a dependency; without it (or for
  options the kernel doesn't cover) it falls back to `scipy.optimize.least_squares`.
- **Retry a barrierless reaction in a solvent** (`mepd discovery nanoreactor-retry`, web: the reaction card).
  A reactor reaction with no ends to search between in the gas phase (barrierless, products falling back,
  falling apart) can be tried again in an implicit solvent: its ends are re-optimized from the run's saved MD
  frames at the same level plus the solvent, saved as a profile of its own ("default in water"). If they hold,
  they join Explore as an edge at that level with Find TS; the card lists each solvent tried and its outcome.
- **Back means back in the web UI**: every page (a tab, a calculation, one of its runs) is a browser history
  step, so the browser's back and forward, a phone's back gesture and the job page's ← walk through what you
  opened; a reload stays on the page. A follow-up's page (substituent effects, solvent, a VRI check) says which
  results it came **from**, with a link; queuing one offers **Open it**, and its card links to its page.
  Substituent results number atoms from 1, like the picker and every viewer on the page.
- **Edit in Design is a tile**: under Molecule for a molecule, under Reaction for an edge (both ends).
- **Atom mapping in plain words**: candidates are named for what they are (Fewest bond changes, Best geometric
  fit, Equivalent atoms swapped, As given, Other mechanism), one line says whether the end was renumbered, and
  the fit reads "ends RMSD 1.44 bohr". The method details moved to hover text and a "?".
- **Substituent effects picked on the molecule**: tap atoms of the transition state in 3D to choose where
  groups go (a hydrogen, or an atom carrying one), pick groups from a short palette (More groups for the rest),
  and see how many variants that makes. A link loads the reaction into Design to change one group by hand.
  Replaces the wall of group buttons and the box for 0-based atom numbers.
- **A path search's results open on an overview**, like a reaction's report: the lowest barrier, how many
  channels, ΔE and whether the IRC connects the ends; an energy diagram with every channel; and a table of them.
  Click a channel for its 3D path below. Details (search summary, warnings, the atom mapping, now folded until
  clicked) and the follow-up calculations move to the bottom.
- **Web UI tools grouped by scale**: a selection's tools sit under **Molecule** (Optimize, Conformers, Complex),
  **Reaction** (Pick products, Transition state, Channels, Valley-ridge inflection) and **Network** (Reactor,
  Network expansion, Retrosynthesis), the same groups in the same order for any selection.
  Above them, a **surroundings switch** (Gas phase · Solvent · Explicit · Protein) applies to every scale:
  Solvent opens Explore › Conditions, Explicit and Protein build the QM/MM system (or go to the one already
  built), and a QM/MM system's tools are the same groups, run embedded. Retrosynthesis has its own card; Optimize
  offers Minimum or Transition state (the former "TS from a guess"); Edit in Design and Its reactions are
  buttons above the tools.

- **The demo needs no password** (mepd.atomsforhumanity.org). Opening the page makes a private workspace
  at once; `MEPD_DEMO_PASSWORD` / `--demo-password` is now optional and gates the demo only when set (the
  k8s manifest no longer sets it; `deploy/demo/run.sh` still uses one). The workspace is made on the page's
  first API call, so crawlers leave nothing on disk. In the open demo, Log out is **Delete workspace** (with
  the same warning page). mepd no longer generates or reads `.demo_password` itself.
- **Demo: logging out deletes the visitor's workspace.** Log out now opens a warning page; its button stops
  the visitor's calculations and interactive reactors and deletes everything under `visitors/<id>/`. Before,
  logging out only dropped the cookie and left the workspace on disk, unreachable. A visitor who closes the tab
  instead keeps their workspace. A GET of `/logout` only shows the warning; deletion needs the page's POST.
- Web UI on phones: the first screen shows the molecule's 3D preview right under the choices; the reactor's 3D
  view leaves room for its controls, counts reactions on the view and offers Find its barrier under it; job
  pages stack their header, scroll their tabs sideways and wrap the step bar; Explore shows the graph above
  the structure list; a new page opens at its top. Reloading while an interactive reactor runs returns to it.
- The interactive reactor says how to make a reaction when none has happened after 4 ps (left alone, few
  do), and a run with none offers Run it again with the same mix and tips. Unlock toasts skip the first steps.
- Web UI, less text and fewer controls: the selected molecule's actions are icon tiles grouped under short
  headings, one form open at a time under its group; field help moved into tooltips; square 4 px corners
  instead of pills; the reverse barrier is its own arrow in Explore; the interactive reactor has a wall-size
  slider and works by touch. Removed the top bar's New calculation and the sidebar's Add (molecules come from
  Design, or drop .xyz files on the sidebar); Level of theory and Confirm minima moved to Settings.

- **FAIR-Chem (UMA) no longer compiles the model by default** (`fairchem_engine_kwds.inference_settings`).
  mepd's `default` is now the uncompiled model; `compile` is fairchem's own default (merged experts plus
  torch.compile), and `turbo` stays. Compiling cost 20-40 s in every process that loads the model, and again
  for each new batch size, while mepd starts one per job and per parallel worker (the demo log showed 7
  compiles in one Find TS). On an RTX 5090 (21 atoms): ready in 8 s instead of 21-40 s, 0.025 s per gradient
  instead of 0.010 s once compiled, the same energies to 1e-7 Eh. A Find TS (FSM-TS, allyl vinyl ether, same
  endpoints, two runs each): 148 and 172 s instead of 278 and 191 s. Saved profiles with `default` get the new
  behavior.

- **Faster analysis after the path searches** (Reaction channels, Sample more paths, Stop & analyze). Each
  pair's TS optimizations and IRCs start as soon as its search finishes, in processes of their own beside the
  searches still running, instead of all waiting for the last search. Once no search is left, they run on as
  many processes as the searches had (pairs x branches x images) instead of `--workers`. A g-xTB IRC runs its
  two branches at once (the same path, bit for bit, in about half the time).
  A TS optimization that failed is recorded (`ts/<label>_tsopt_failed.txt`), so Sample more paths does not
  spend the same time failing again. Allyl vinyl ether -> pent-4-enal (2 workers): 109 s -> 92 s, 33 s -> 2 s
  left after the last search.
- **Nanoreactor refinement runs species and reactions at once** (`--refine-workers`, default one per core,
  for g-xTB and QCOP engines; others one at a time, as before). Live minimization streams are now per thread.

- **FSM-TS falls back to GSM, not NEB** (`[path_min_inputs] fallback = "GSM" | "NEB" | "none"`,
  overrides in `gsm_inputs` / `neb_inputs`). On 20 KAIST reactions GSM found the lowest channel more often
  than NEB. Without a GSM binary, or when GSM fails, the pair goes to NEB. `neb_fallback = false` still
  turns the fallback off.
- **FSM-TS defaults to a coarse string: 3 beads (`min_images`) and 3 minimization steps per growth
  (`max_min_iter`)**, down from FSM's 10 and 100. FNEB keeps its defaults.
- **Kinetics: the degree-of-control bars say what they mean.** Each reads "3.2× more" or "1.6× less": what
  lowering that TS, or stabilizing that species, by 1 kcal/mol does to the target (X is in the tooltip).
  "No barrier controls it" says equilibrium only when the run has stopped changing.
- **Kinetics: the amounts chart and the result use the time unit the run was set up in**, not always seconds.
- **`mepd web` no longer handles HTTPS; it is a plain HTTP app.** TLS and HTTPS policy belong to the proxy in
  front (here, Cloudflare). Removed from demo mode:
  - the redirect of plain-HTTP requests to HTTPS (it read `X-Forwarded-Proto`/`CF-Visitor`);
  - the `Strict-Transport-Security` header.

  Removed from both modes: login cookies were marked `Secure` based on the same headers. Set "Always Use
  HTTPS" and HSTS in Cloudflare instead.
- **No lockout after failed logins, in either mode.** Logins used to be blocked after 10 failures per
  address in 10 minutes. Behind a proxy every visitor can share one address, so a few typos from anyone
  locked every tester out. A wrong password still waits 0.5 s. The protection is a long random password;
  rate limiting, if wanted, belongs at the proxy (e.g. a Cloudflare rule), which sees real addresses.

- **Gated models (UMA, eSEN) are usable once their weights are on the machine, in demo mode too.** Demo mode
  refused every gated model in testers' profiles, and the model menu labelled them "Hugging Face access
  needed". That holds only when the weights still have to be downloaded with a login. A gated model whose
  weights are already in fairchem's cache, as UMA is in the image, now runs like any other model
  (`mepd.engines.mlip.weights_available`).
- **The "FAIR-Chem model" engine works in demo mode.** It refused `engine_name = "fairchem"`, although it is
  the same engine (`FAIRChemEngine`) a `mlip` profile with a UMA model uses, with FAIR-Chem's own settings
  (`task`, `inference_settings`). Its model is checked like any other: blank means `uma-s-1p2p1`. The demo's
  Settings menu now shows the engines the demo doesn't run greyed out, with the reason, instead of letting a
  tester pick one and fail on save.
- **Demo mode blocks only what would hand a tester the server.** It worked from an allowlist that new
  features had fallen behind. Unblocked:
  - the operations Conformers, Substituent effects, Mechanical force, Minimize the design, Optimize the design
    as a TS, Sample more paths, Place in a protein (QM/MM) and QM/MM system at this site;
  - the Psi4 engine;
  - the ReactionT5 and AiZynthFinder retrosynthesis methods, the ZINC stock, and step verification.

  Still blocked:
  - reading server files;
  - the ASE, QCCompute and ChemCloud engines;
  - programs, paths and credentials in profiles, now including Psi4's `python`;
  - local-LLM retrosynthesis.

  A test now fails if an operation is added without a decision for the demo.
- **Demo limits are fully configurable.** As well as numbers, the tables of per-operation caps and timeouts,
  profile caps, interactive-reactor and QM/MM limits take JSON merged into the defaults
  (`MEPD_DEMO_CAPS='{"channels": {"workers": 8}}'`), and misspelled names stop the server. New limit
  `psi4_max_memory_gb` (16 GB): Psi4's memory is text, which the numeric caps did not see. The beta manifest
  sizes the limits for afh-c04.
- **Demo mode offers only models that are installed.** It used to accept Orb and MACE, which can't be
  installed alongside fairchem and so aren't in the image; a tester's job with them failed at run time.

### Removed

- **Web demo: compute is no longer limited.** `DemoPolicy.limit_compute` (off) turns off every compute limit of the public demo: atoms and structures per visitor, calculations at a time and kept, each operation's capped settings (workers, rounds, conformers, MD time...), run time per calculation, the interactive reactors' time and per-visitor count, a profile's parallelism and Psi4 memory, and QM/MM sizes. What may run at all and the blocks on server files, programs, URLs and credentials still apply, and work still queues (64 calculations at once on mepd.afh.org, 8 per workspace). The k8s manifest drops the overrides that sized the old limits. Setting `limit_compute = True` restores them all.

- **Web: the Reacting mixture is no longer offered as a tool.** It sat silent: each seed ran up to 15 minutes before anything reached its page, and a complex went in as one molecule (3 water + 3 methane + 3 ammonia + 3 H2 became one 42-atom feed, seeded alone and as an 84-atom pair). Several molecules that should react together are a complex grown by Network expansion, which shows its live network from the start. Older mixture jobs still open and resume (`mepd discovery mixture` is unchanged). With several molecules selected, Network expansion's card now says it runs one expansion per molecule, each alone, and points to the complex; the Discover step opens the Complex tool with Network expansion.

### Fixed
- **Explorer: free-energy kinetics no longer turn electronic over one structure, and the summary says what they used.** An expansion asked for free-energy kinetics ran the whole network on electronic energies when any structure within reach had no thermal correction, or any open step no TS file, with no word for the former; summary.json still read `kinetics_energy: free`. The glycine landing network (1000 K) lost its free energies over one TS of 7724 corrections: GFN2-xTB's SCF did not converge at it in the `xtb --bhess` run that only reads the shape (linear?, rotational symmetry number); the engine's own Hessian there was fine. Now (1) where GFN2's SCF fails, the shape comes from the same xtb analysis in a GFN-FF run (no SCF; the same shape as GFN2 on 983 of 985 test structures, glycine's network's species and TSs and 20 small molecules, the other 2, H2O2 and one 6-atom molecule, σ = 2 with GFN-FF and 1 with GFN2: `--bhess` relaxes the geometry a little with each method, so the shape is not strictly method-free); (2) a structure still without a correction closes only its own steps (a TS its step; a species every step it is an end of), so every open barrier is a free energy at both ends; only the seed's failure leaves the network electronic; (3) a step without a TS file closes alone. Each round's kinetics record `energy_basis` ("free" or "electronic") and `free_energy_gaps` (kind, species index or step label, reason, steps closed); summary.json's `steering` adds `kinetics_energy_used`, `kinetics_energy_basis` and `free_energy_gaps` next to `kinetics_energy`, and a warning when free was asked for and electronic used. Runs where every correction succeeds are unchanged.

- **`converged` in `tree.json` says whether the node's path search reached its own stopping criterion.** It was `true` for every node whose path minimizer returned, also for a search stopped at its iteration limit (every one of 1,346 GSM runs and of 567 FSM-TS nodes looked at). Each path minimizer now reports it itself (`PathMinimizer.search_converged`) and `tree.json` and the live `nodes.jsonl` write that value, without inferring anything:
  - NEB: the band met its convergence criteria (or, with `ts_converged_stop`, the TS region did); false at the step limit, after an early elementary-step check, and when the search raised.
  - Freezing string (FNEB): the string is complete; false at `max_grow_iter`.
  - FSM-TS: the string is complete and the TS optimization converged with one imaginary mode and the pseudo-IRC decided the pair (one step, or a split); after a fallback, what the GSM or NEB that made the path reports; false when the TS was discarded and no fallback ran.
  - GSM: GSM's own converged end (`-TS-`/`-XTS-`), not its iteration limit or an early stop.
  - MLP-GI: the last stage ended on its own test, not its step limit. geomeTRIC NEB: geomeTRIC's force test on the returned band. DL-Find NEB: `null`, its output is not read for this.
  - A node without a path search (skipped, pruned, failed before the search) keeps `null`; a node that split says what its own search did.
  - Nothing a search does changes: MSMEP's own `converged` ("the path search returned", which decides which pairs count as already searched) is as before.
  - The web's optimization tree now shows its warning mark (⚠) on searches that stopped at their limit; before, it could not. `tree.json` files of earlier runs are not rewritten: their `converged` keeps the old meaning. `tests/test_tree_converged.py`.
- **`mepd channels`: the docs and option help say what the code does** (`docs/channels_candidates.md`, `mepd channels --help`; no behaviour changes).
  - Defaults: `--n-conformers` is 50 (the page said 0, no cap) and `--rmsd-cutoff` 0.1 bohr (the page said 0.5); the web form's `n_conformers` starts from 0.
  - Mapping variants are capped at a fixed 200 per mechanism (`MAPPING_CANDIDATE_LIMIT`), not by `--atom-mapping-candidates` (default 3, the most path searches of a `--pair-from` run).
  - Deduplication: the first pass walks from the lowest backend energy up and applies the `--n-conformers` cap by farthest-point selection; the pass after the engine minimization walks the pool in that same order, not by the engine's energies, and its result depends on the order.
  - Mirror images: when exactly one end is achiral its pool gets the missing mirror images added instead of merged, pairs are then selected in two halves (2K per mechanism), and a start from the wrong face is ranked last; a pool with a conformer that is its own mirror image still gives mirror-image pairs.
  - `--pairs-per-mechanism`: with the default metric pairs are ranked by the endpoint RMSD of snap's pick, not by a geodesic score (help text and section 7).
  - The error for an unknown `--atom-mapping-metric` lists the seven accepted names, not only the four offered.
  - Left as they are, because other fixes change the behaviour they describe: the same-transition-state rule (1 kcal/mol, 1 bohr, the distance-list fallback), the barrier's zero (section 10 and `barrier_kcal` in `searches.json`), the chair/boat row of the validation table, and the warning for a start and end of one species.
- **`mepd channels`: a rerun into the same folder reuses only what belongs to it** (three defects; shared by every caller of the pair runner: `channels`, `--network-completion`, `network-splits`, the explorer).
  - **A pair folder is reused only for the two structures it was searched for.** A finished `pairs/pair_<i>_<j>/` was skipped by its name alone, and the name is two positions in conformer pools that a rerun samples again: with another seed, cap or backend the old tree was taken as the result of a different pair. Each search now writes `pair_identity.json` (one sha256 of both structures: symbols, charge, multiplicity, geometry rounded to 0.001 bohr, in their atom order, which carries the mapping) and a rerun compares it. A folder from before that file is compared by the ends of its stored root path (same symbols, every interatomic distance within 0.002 bohr; the stored ends repeat the searched structures to 3e-6 bohr in 319 of 319 trees checked), so earlier runs still resume. A folder of another pair is neither reused nor deleted: it is moved to `pairs-replaced/pair_<i>_<j>.<date-time>/` with the TS and IRC files written under its label, a warning says so, and the pair is searched.
  - **A label never names two searches.** When the end pool grew, a label an earlier run gave a renumbered product (`pair_0_3`) became a plain conformer pair's. `pair_mechanisms.json` now reserves every label ever given out; a pair whose own label is taken gets a new one, and a label whose search moved is listed as `retired`.
  - **The classification is written afresh.** `channels/`, `alternate-channels/` and `offtarget-exit-channels/` (these three, by name) are removed when a run is about to classify, so a step that was an off-target exit and is now part of a route is no longer reported twice.
  - **A TS on disk without its IRC gets it.** A run stopped between writing `ts/<label>.xyz` and its IRC left a TS that every rerun took as finished (17 such files in 12 local runs). The IRC now runs on the stored TS (which is not optimized again). `<label>_irc_failed.txt` gets a second line with the IRC's numerics (`irc numerics: <numerics_epoch("irc")>`; the first line stays the reason), and an IRC whose failure note is from other numerics, or from before notes carried them, is run again once.
  - **Numerics:** none for a run into an empty folder (no epoch moves). A rerun into an existing folder can report differently from before: that is the fix (pairs searched that were wrongly skipped, IRCs run that were owed, no stale classification).
  - `mepd/cli_common.py` (`_pair_identity`, `_stored_pair_is_this_pair`, `_move_pair_aside`, `_irc_failure_is_current`), `mepd/channel_search.py` (`_expand_pairs_by_mechanism`, `_irc_owed`, `_ts_and_irc_once`, `_discover_channels`); `tests/test_channels_reruns.py`.
- **Provenance: a new uncommitted file in `mepd/` counts as an uncommitted edit.** `code_state()` used `git diff HEAD`, which ignores untracked files, so a checkout with a new module that changed numbers was reported clean. Untracked files git doesn't ignore now set `dirty`, are listed, and enter `diff_sha256` (a tracked edit alone hashes as before).
- **NEB: the path tangent no longer carries rigid rotation, so a converged band converges.** Neighbouring images differ by a little rigid rotation as well as by the reaction. Left in the tangent, it went into both the perpendicular gradient and the spring force, which then carried rigid parts that cancelled only in their sum (the NEB gradient, whose rigid motion was already projected out). On a converged band the summed gradient was ~1e-5 while g_perp and the TS spring force stayed above their thresholds, so the band ran on to its step cap. The tangent at a molecular image now has translation and rotation about the image's centroid removed before use (`chainhelpers._tangent_without_rigid_motion`; found by team42). **Numerics:** NEB paths, their TS guesses and everything after them change. On team42's 24 development reactions (g-xTB 2.0.1 through axtb, mepd's CG NEB, seed 0, together with the speed changes under Changed): band gradients median 926 → 626, p90 5691 → 1243, sum 46,628 → 16,902; all gradients 52,948 → 21,731; 19 verified both ways. hcooh_dehydration went from failed to verified and claisen_ave from verified to not connected (its TS refinement lands on another saddle; CG with this tangent loses it in team42's core too, FIRE and L-BFGS keep it); every other verified barrier is unchanged to 1e-3 kcal/mol. Data: `data/runs/colton-mepd-takeover/neb-package-2026-11-17`. `tests/test_neb_rigid_tangent.py`.
- **NEB no longer crashes when the SCF fails at a band geometry with axtb.** axtb raises the base `ElectronicStructureError`; NEB's step rollback and step shrinking caught only `ExternalProgramError` (the xtb program's subclass), so the band stopped with an error. Both now catch the base class and recover as before (roll back 5 steps and retry once; shrink the step). `tests/test_neb_explosion.py`.
- **Frequencies: translations and rotations are projected out, not taken to be the six smallest modes.** `build_hessian_result_from_matrix`, the analysis every engine without its own uses, dropped the 6 (5 for a diatomic) eigenvalues of smallest magnitude of the mass-weighted Hessian as translation and rotation. Away from a stationary point, at a TS with a soft imaginary mode, or with a finite-difference Hessian's noise along rigid-body motion, those could include a real vibration and leave a rigid-body one in: a TS with a −15 cm⁻¹ mode and 50 cm⁻¹ of rigid-body noise read as having no imaginary mode (`tests/test_frequencies_projection.py`). It now projects rigid-body motion out of the mass-weighted Hessian and drops the projected directions by their overlap with it (`mepd.discovery.vri.projected_frequencies`, which g-xTB on axtb already used); linear molecules keep both bends. Modes are Cartesian displacements (they were mass-weighted vectors), so saddle-escape displacements along them change direction slightly. **Numerics:** frequency checks (one imaginary mode at a TS, none at a minimum), saddle escapes and thermochemistry can change on the levels that use this analysis: MLIPs and FAIRChem (ASE engines), ORCA, Psi4, TeraChem, GFN-FF/GFN2/GFN1 through `XTBEngine`/`GFNFFEngine` (QM/MM included), the modified engines (solvation by correction, restraints, pulling forces), the g-xTB program's fallback when its `g98.out` can't be read, and the geomeTRIC IRC's sampling. g-xTB on axtb (in gas phase or in solvent through axtb), the g-xTB program's own analysis and `QCComputeEngine` are unchanged.
- **No more fixed paths in `/tmp`.** A TS search through geomeTRIC (`QCComputeEngine`) wrote its starting Hessian to `/tmp/hess.txt` and read it back, so concurrent searches could start from each other's Hessians; its text is now built in memory. A failed MSMEP branch's output went to a fixed `/tmp/failed_output.qcio`; it now gets a file of its own, whose path is printed.
- **An engine no longer returns an energy or gradient that another level computed.** A node caches its energy and gradient, and every engine used to return whatever a node had cached, whichever engine had computed it. So a structure computed in the gas phase came back from a solvated engine with its gas-phase energy (`SolvatedEngine` skipped any node with a cache), from g-xTB in solvent through axtb the same way, and from any other engine at another level; `barrier_kcal(ts, reactants, engine)` used cached energies from any level. Now each engine has a level (`mepd.engines.engine.cache_level`: its type and scientific settings, through any engine it wraps, not threads, pool widths or paths), the energies and gradients it computes are tagged with it (`StructureNode._cached_level`, kept by copies and serialization, cleared by new coordinates), and an engine at another level recomputes. The guard sits on the `Engine` base class, around `compute_energies`, `compute_gradients` and the optimization, TS and IRC methods, so every engine has it. A cache set outside engines (read from a file) has no tag and is used as before. `barrier_kcal` with an engine puts every energy at that engine's level. `tests/test_cache_levels.py`.
- **`mepd channels` and `mepd discovery expand` behave as before the relay scan's changes unless a molecule is asked for (`--explore-molecule`).** The pruning of symmetry-equivalent explored mechanisms, the queue in ranked order (pair folder names), follow-ups sharing the search lanes and `searches.json` apply only then; `searches.json` reads a tree or an IRC only once its pair or follow-up has finished, and a failed write never stops a run. `tests/test_channels_plain_as_develop.py`, `tests/test_channels_searches_json.py`, `tests/test_atom_mapping.py`.
- **`mepd addmol`: the parent's standard state and steering level for every row.** Free energies the tool adds are at the query's standard state (a 1 atm parent was mixed with 1 M); rows beside steered parent steps are steered too with `--steer` (balanced in atoms on either reference), and unsteered ones there are left out of the kinetics; a given TS names the candidate before a parent species of its kind; the frequency cache key holds the engine's level. Processes: a dead worker no longer ends a candidate, scans are stopped on every exit, a cut stops the workers, `--jobs` passes a stop on, CPU masks move whole processes, result files are never shared, scans and verification poses start from empty folders.

- **`mepd addmol test`: a TS found by both the verification and a scan counted twice.** Its two rows went into the kinetics as two channels and doubled that rate (formic acid with water: the decarboxylation TS, the same geometry from both layers, CO2 2x). A row of the same molecules and kind whose electronic barrier is within 0.01 kcal/mol of a row from the other layer is now not taken; the scan's line lists it under `found_again`. Also: after the scans the command kept itself on the estimates' cores, so a second candidate of the same command ran on those few cores; it now gives them back. `tests/test_addmol_parent.py`.

- **`mepd addmol` read-out: a row found for a net reaction was credited with lowering each of the reaction's parent steps from that step's own TS.** A shuttle step (the same reaction with a molecule on both sides, its TS higher) read as lowered by tens of kcal/mol by a row no lower than the reaction's best parent TS. Each step row is now compared from its reaction's lowest parent TS (`before`; `before_this_step`, `reaction_steps`); the kinetics were not affected. `target_route_settled` gains `rests_on` and `changed_after_settled`; an explorer-run query built before the molecule-fit fix is refused; candidates given as SMILES are named. `tests/test_addmol.py`, `tests/test_addmol_parent.py`.

- **`mepd addmol query` on an explorer run: boxes entered the molecule fit on their electronic energy.** `mepd.discovery.parent.network` gave a thermal correction only to the ends of the verified steps; the found boxes that are their mirror images (mirror images share the lower energy) and the found ends of their mirror twins went into the fit uncorrected, a thermal correction (tens of kcal/mol) low, and took their molecules with them (on the aldol parent: 4 species by 51 to 72 kcal/mol, 57 of 102 by more than 1). They are corrected like the others now. Species the boxes fix only together are marked `g_fixed_only_together` and named in the notes. `tests/test_addmol_parent.py`.
- **Web: a job that ends by itself takes the processes it started with it.** A network expansion stopped with Stop & analyze during a nanoreactor batch exited in 3 s, and its 10 MD processes kept running at a full core each for minutes, outside any job. Cancel already signalled the job's whole process group; now the job runner does the same whenever the job ends (SIGTERM, then SIGKILL on Linux for anything left after 3 s). Rerun with Stop at 5 s, during the MD: 0 processes left (10 without the change).
- **Explorer: free-energy kinetics no longer turn electronic over one structure, and the summary says what they used.** An expansion asked for free-energy kinetics ran the whole network on electronic energies when any structure within reach had no thermal correction, or any open step no TS file, with no word for the former; summary.json still read `kinetics_energy: free`. The glycine landing network (1000 K) lost its free energies over one TS of 7724 corrections: GFN2-xTB's SCF did not converge at it in the `xtb --bhess` run that only reads the shape (linear?, rotational symmetry number); the engine's own Hessian there was fine. Now (1) where GFN2's SCF fails, the shape comes from the same xtb analysis in a GFN-FF run (no SCF; the same shape as GFN2 on 983 of 985 test structures, glycine's network's species and TSs and 20 small molecules, the other 2, H2O2 and one 6-atom molecule, σ = 2 with GFN-FF and 1 with GFN2: `--bhess` relaxes the geometry a little with each method, so the shape is not strictly method-free); (2) a structure still without a correction closes only its own steps (a TS its step; a species every step it is an end of), so every open barrier is a free energy at both ends; only the seed's failure leaves the network electronic; (3) a step without a TS file closes alone. Each round's kinetics record `energy_basis` ("free" or "electronic") and `free_energy_gaps` (kind, species index or step label, reason, steps closed); summary.json's `steering` adds `kinetics_energy_used`, `kinetics_energy_basis` and `free_energy_gaps` next to `kinetics_energy`, and a warning when free was asked for and electronic used. Runs where every correction succeeds are unchanged.

- **Web on touch screens: a swipe on a 3D view scrolls the page.** The molecule viewer took every touch to rotate, and on a phone it fills the middle of the selection panel (and of result pages), so most swipes scrolled nothing. A cover now passes swipes to the page; a tap on the view turns rotating on ("Tap to rotate"), Done turns it off. Mouse screens are unchanged.
- **Web: the selection panel scrolls as one, on every screen.** Its name, 3D view and details took up to 55 % of the panel with a scroller of their own, leaving the tools (and their forms) a narrow strip below; they now scroll away with the tools, and the panel's head stays on top. (Phones got this for the bottom sheet first.)
- **Web: Retrosynthesis is no longer offered for a complex.** It plans routes to one molecule, so on a complex it always failed ("the target must be one molecule").
- **Web on phones: a calculation can be started again (network expansion included).** The selection's bottom sheet kept its name, 3D view and tabs pinned and gave the tools a ~130 px strip at its bottom, under the Calculations bar: a swipe on the sheet moved nothing, so tools such as Network expansion, and their Run button, were out of reach by touch. On phones the whole sheet now scrolls (its header stays on top).
- **Web: a molecule added again is no longer stuck "optimizing".** The second copy's minimization relaxes onto the conformer the molecule already has, and that path never cleared the status, so every calculation on it was refused ("still being optimized") for good. A finished minimization now settles the status unless another one still works on the structure, and a stale status with no minimization queued or running settles when a calculation is asked for (workspaces already stuck heal themselves). Tests: `tests/test_readd_optimizing.py`.

- **Local runs use one BLAS thread per process.** numpy and scipy's OpenBLAS starts a thread per core unless told otherwise, on top of mepd's own parallelism. Run from a local `mepd web`, one g-xTB minimization of 14 small molecules (`mepd optimize`, qcopt, whose internal-coordinate solves are numpy) ran on 11 of 24 cores and managed 5 steps in 40 s; with one thread, 500 steps in 24 s on one core. Importing mepd now sets `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 unless they are set, as the container image and afh jobs already did. `OMP_NUM_THREADS` is unchanged.
- **`mepd optimize` (the web's Optimize and Minimize the design) takes up to 3000 steps, not 500.** A design of 14 small molecules (4 CH₄, 4 H₂O, 4 NH₃, 2 H₂) at g-xTB failed after 500 qcopt steps with its energy still falling (−60 kcal/mol); it converges in 539. A profile's `[geometry_optimizer_kwds] maxit` still sets the limit. Other commands' minimizations keep 500.
- **Web: a finished network expansion's end holds the run's own final species and amounts.** The last live kinetics can predate a run's last species: on isoprene + methyl acrylate the meta adduct's mirror twin (a fifth of the material) came after it, so the live network's end showed 81 % of the material. The end now takes the species and final amounts from summary.json, virtual mirror images counted with the species they mirror.
- **Web: mid-run, the live network showed no route to the main product** of runs on develop's explorer: a frame kept its 90 steps lowest barrier first, and the steps whose TS lies below one of its ends (negative "barriers") filled them, so from a few minutes in a methyl formate run showed only those. They now rank after the real ones. Also: a finished run's last moment is timed when it ended, not when it is looked at; a species an IRC end made is drawn while the run is on (it was a broken image until the run wrote its species).

- **The ORCA engine works with qccodec 0.21 and later.** qccodec 0.21's `encode()` returns its input files in
  `.files` instead of `.input_file` and `.geometry_file`, so `OrcaEngine` failed with an `AttributeError`. It now
  writes every file the codec returns, and still reads the old attributes on older qccodec (`tests/test_orca_engine.py`
  passes on both).

- **`mepd optimize` on a single atom** (an ion such as Cl⁻, Br⁻, H⁻) failed with an AssertionError in the optimizer, which left halide ions without energies and kept them out of kinetics. An atom now gets one single point and counts as a minimum by definition (no Hessian).

- **Explorer, async: a run stopped by `max_species` ends with what it has**, as one out of time does: no IRC checks or
  whole channel searches after its queue (unbudgeted), and no steering single point queued into the closed queue
  (`AttributeError: 'NoneType' object has no attribute 'submit'`). F0007 with a version of this branch that
  channel-sampled every IRC-end pair reached 200 species at 1459 s of 1800, then ran channel searches for 40 minutes
  and failed without a summary.

- **Kinetics crashed on networks slower than their time span** ("Values in `t_eval` are not within `t_span`",
  `mepd.discovery.kinetics.simulate` and `mepd.conditions.simulate_first_order`). With only slow steps, as just
  after an explorer's first TS, the time samples ran from `time_s` to `time_s`, and `geomspace` could put one a
  rounding error past the end, which `solve_ivp` refuses. This depended on the value: 2 ms (methyl formate),
  3, 7 and 20 ms and 7200 s failed; 1 ms did not.
  - Samples past the end are now dropped and the last is pinned to `time_s`, as `mepd.microkinetics` already did.

- **Orbitals in busy workspaces are fast again.** Looking up a calculation's own SCF scanned every line its
  index.jsonl ever got (346,218 lines in one workspace's 15 jobs, for about 15,000 molden files still kept),
  fitting a rotation to each: 1.4 s per frame, serialized across threads. Now only the entries whose files
  exist are read (then the index is read on from where it stopped), their positions compared as one array,
  and a rotation fitted only where every atom's distance to the centroid agrees: 0.4 ms, the same answers on
  all 512 test lookups there. Bond orbitals' integrals and localization are compiled (numba, threads run them
  at once): building a 20-atom path's frames went from 2.6 s to 0.07 s each (30 frames: 77 s to 2 s), a
  75-atom frame from 4.2 s to 1.2 s. Whole and Fragments use the same lookup.
- **Async explorer with the reactor: species past the seed were never expanded** (from 07c1cd9, the reactor's
  energy cutoff). The proposal job read the species it expands from the explorer's network inside the queue's
  pool worker, whose copy of the network is the one from when the pool was forked (only the seed): every
  proposal job for another species raised IndexError, and the network grew only by the seed's own proposals,
  IRC ends and channel sampling. The reactor's options for a species are now made when its proposals are
  queued, in the main process. A failed proposal job is now listed under the round's `proposals_failed`
  instead of its `sources` (it had counted as an expansion, so a run could end "converged" with expansions
  missing), and the queue's `job` event in network_aware.jsonl carries the failure (`why`). A test runs the
  queue's jobs in a forked worker, as the real pool does.

- **Explorer free energies: a TS's spectators also count bound, when that is lower.** Counting a
  molecule whose bonds don't change apart (at the standard state) drops whatever it does to the TS
  electronically, so a catalyst acting only through an H-bond, an ion pair or a dative contact lost its
  catalysis. A TS with spectators now also gets its correction bound (the whole complex, one molecule, as
  before 9bdac62), and the TS takes the lower of the two (`free_energy.both_channels`). Not the two rates
  added: the apart free energy already lets a spectator roam the whole standard-state volume, the positions
  next to the TS included, so a sum would count a spectator that does nothing for the TS twice (a rate up to
  2x too high where the two are close: RT ln 2, 1.4 kcal/mol at 1000 K). One extra Hessian per TS with spectators, cached with the TS (and in the TS
  job's precomputed correction). The steering single points (and `refine_energies`) move each channel by its
  own single point -- reacting complex and spectators apart, or the whole TS -- before taking the lower
  (`channels_shift`). On j_4e10ef7a (g-xTB, 1 M, recomputed offline): at 1000 K, apart wins on all 40 steps
  with spectators (by 5.7-51.7 kcal/mol), so nothing changes; at 500 K, bound wins on 15 of them (by up to
  20.6 kcal/mol, e.g. `pair_0_9_leaf_3` 0->1: 70.6 apart -> 51.5). Unimolecular formic acid is unchanged.

- **Species identity: one molecule no longer splits in two by its atom numbering.** The stereo SMILES that
  tells species apart (`_stereo_smiles`, used by `same_molecule`, the reactor's and nanoreactor's product keys
  and the mixture's molecule keys) puts the atoms in a canonical order that fixes them only up to the graph's
  symmetry, and a tie in the bond orders falls on whichever equivalent atom comes first. Dihydroxycarbene
  HO-C-OH is written [C-]=[OH+], so its formal C=O landed on either O and its syn/anti conformer read as E or
  Z by numbering alone: every HCOOH run held the carbene twice (species 2 and 4, same energy to 1e-10 Eh).
  When a SMILES has E/Z marks, each equivalent order of the heavy atoms (up to 24) is now read too and the
  distinct SMILES are kept, sorted and joined by "|": one key per geometry whatever the numbering. Where they
  agree, nothing changes, so real E/Z isomers stay apart and so do the carbene's three conformers. Rescored
  offline, the HCOOH selectivity is unchanged at 27.6: the carbene steps are out of reach.

- **Explorer: one TS found twice counts as one channel.** A TS asked for one pair whose IRC lands on the ends
  of a step with that very TS (or a channel search finding it again) was kept as a parallel channel, and each
  copy got its own mirror-image twin: formic acid's dehydration TS counted 3x (develop) or 4x (reactor at
  2200 K) against decarboxylation's 2x, so dehydration:decarboxylation read 41.4 or 55.2 where the network
  gives 27.6 (g-xTB, 1500 K). A step is now the same TS as another between the same two species when their
  energies agree within 0.1 kcal/mol and their geometries superimpose (proper rotation, identical atoms in
  any order); it is checked when the step is added and again when its IRC gives it its real ends. A mirror
  image (the twin TS) and another conformer's TS stay distinct channels. `mirror.superimposable` now matches
  identical atoms in any order (the isomorphisms of the two structures' graphs, not only one structure's
  automorphisms), so a twin found under another numbering is recognised as that twin. Rescored offline:
  develop's HCOOH run 41.4 -> 27.6, integration's 2200 K run 55.2 -> 27.6, integration at 1800 K 27.6
  unchanged.

- **Explorer free energies: a TS's spectators count apart, as in its species.** A species of several molecules
  counts them apart at the standard state; a TS counted as one complex, so in a cluster seed a step between two
  molecules paid its spectators' association entropy on top of its barrier (about +20 to +50 kcal/mol at
  1000 K on (HCOOH)4). Now a TS's reacting complex -- the connected pieces of the union of its step's two ends'
  bond graphs that hold a bond made or broken -- stays whole and loses its reaction mode, and each spectator
  counts apart with its own electronic energy, as the species' molecules do (`free_energy.ts_groups`). The ends
  are the step's IRC ends, else the two structures its TS search started from (written by the TS job as
  `ts/<label>_ends.xyz`), else its two species; ends whose bonds don't bracket the TS's leave it whole (said).
  Not from the TS geometry alone: partly formed bonds are long, and a distance split can cut the reacting
  complex in two. The steering single points (`_steer_shifts`) and `refine_energies` split TSs the same way.
  Channel steps now record their IRC (`files["irc"]`). On j_4e10ef7a (recomputed offline), e.g. step
  `ch_0_2_6` 0->2: 80.2 -> 48.4 kcal/mol; steps through species 4: 120-157 -> 75-109. A step whose
  molecules all react (`fast_0_2`: an addition with three concerted proton transfers round the tetramer) and
  unimolecular formic acid are unchanged.
- **Explorer summary: a step out of the kinetics' reach has no kinetics barrier, not ~800 kcal/mol.** Such a
  step is closed (its TS + 1 Hartree, so it carries no rate) and `kinetics_barrier_kcal` reported that
  placeholder as its barrier (818-893 kcal/mol for the six closed steps of j_4e10ef7a, 810 for formic acid's
  CO2 + H2 -> CO + H2O). It is now null.

- **Explorer, async: the time budget is a real limit, and the jobs the kinetics need start first.** At the
  budget (or Stop & analyze) the running jobs are cancelled, their worker processes killed with what they
  started, instead of awaited, and the run goes straight to its analysis: the final IRC pass and the final
  channel sampling (full path searches) no longer run after the queue, unbudgeted (they ran 50 min past a
  1 h budget in a (HCOOH)4 run). Waiting jobs start by rank, in queue order within one: steering single
  points, then IRC checks, then proposals, TS searches and channel sampling, then path-search pieces. A
  job that needs several workers (proposals: all of them; channel sampling 3) no longer waits while
  narrower jobs queued after it take each free worker: after 60 s (`wide_wait_s`) the jobs behind it wait
  until half its workers are free, and it starts on those. A channel-sampling job takes at most half the
  workers (it took 3 of 4, so one sat idle beside it). Proposals for species the kinetics populate never ran in a 15-min (HCOOH)2 run for that. IRC checks minimize their ends without the
  frequency check (a fifth of their time). `network_aware.jsonl` logs each job's wait and run time.
- **The reactor generator's products are molecules, not atom numberings or hot snapshots.** Each event's
  structure is quenched (collide's 200 steepest-descent steps) and keyed by its stereo SMILES alone; the bond
  set by atom number made the same reaction in another of a cluster's identical molecules a new product, and
  a hot contact that relaxes back to the seed a product at all. Convergence (Good-Turing) counts the reactions
  out of the seed's state, and needs at least 1/`unseen` of them; proposals come most-often-reached first.
  (HCOOH)4 at 1800 K, 48 trajectories of 5 ps: 284 "products" in 332 events (76% seen once) were 79 states,
  27% of events fell back to the seed; the seed's own reactions: 15 products in 54 events (17% seen once).
- **MLIP endpoint minimizations in implicit solvent failed, and runs went on from unminimized endpoints**
  ("Endpoint batch minimization failed (ElectronicStructureError: Electronic structure failed.)").
  Two causes. The endpoints are optimized in threads that share one UMA model on the GPU, and torch's
  lazy load of its CUDA linear algebra is not thread-safe ("lazy wrapper should be called at most
  once"): FAIR-Chem forward passes now take turns. And the `LBFGSLineSearch` optimizer stalls on an MLIP's
  float32 forces where the solvation correction cancels most of the force (`LineSearch failed!`): in ALPB
  water, 6 small molecules x 2 repeats, 9 of 12 converged with UMA and 2 of 12 with AIMNet2, against 12
  of 12 each with `LBFGS`. The FAIR-Chem and MLIP engines (and their Settings defaults) now use `LBFGS`.
- **The Docker image runs GFN-xTB with the official xtb 6.7.1 release** (`XTB_EXECUTABLE=/opt/xtb/bin/xtb`,
  checksum-verified), not conda-forge's, whose CPCM-X gave one energy for every solvent (the test below failed
  in CI, so nothing deployed since 2026-10-28). Not the g-xTB build either: its CPCM-X gives other values
  (HCN in hexane +0.5 kcal/mol, the release -2.2). CREST keeps conda-forge's xtb.
- **CPCM-X solvation energies were the same for every solvent.** With `--cpcmx`, xtb's `energy` file holds the
  conductor-like SCF energy CPCM-X starts from (on HCN: -7.0 kcal/mol in water, THF and hexane alike); mepd now
  reads the printed CPCM-X total (water -5.65, hexane -4.12, as xtb's own dG_solv). xtb also needs CPCM-X's
  full solvent names: DMSO, DMF, CH2Cl2, THF and ether stopped after the SCF (`--cpcmx thf`), and now run as
  `--cpcmx tetrahydrofuran` etc.; methanol, acetone and dioxane, not in CPCM-X's database, no longer offer it.
  xtb's CPCM-X has no gradient (the gas phase's is returned), so profiles and `mepd solvent --mode reoptimize`
  refuse it with that reason; it stays for single points on gas-phase geometries. (#15)
- **The IRC-ends check called identity reactions "no reaction".** Cl- + 1-chloropentane (SN2, the other Cl
  bonded at each end) was flagged "both IRC ends are the same species"; ends now count as the same only when
  the same atoms are bonded.
- **"Electronic structure failed." without the cause** from optimizations and TS searches through ASE: the
  program's error is now part of the message.

- **`run --use-tsopt` after FSM-TS** optimized the TS again from the string's interpolated peak (on QM/MM)
  instead of taking the TS FSM-TS had converged and checked; on KSI step 1 that search ended 108 kcal/mol
  up on another reaction. It now takes FSM-TS's TS and runs only the IRC. (#22)
- **NEB steps that blow up are rejected**: a step that raises an image by more than 1 Eh or a gradient
  100-fold is undone and retried smaller (dt halved); after three, the branch fails instead of MSMEP
  splitting on the wreck (a KSI NEB went to 1e10 kcal/mol in three steps). (#23)
- **xtb no longer mixes electronic temperatures within a path**: once an SCC needed Fermi smearing, the
  engine holds that temperature for every later calculation and computes the rest of the batch (the
  path's images, a Hessian's displacements) again at it. (#24)
- **SMILES endpoints embed the same way every time** (RDKit seeded): the unseeded embedding followed the
  process's random stream, so `mepd channels --start <SMILES>` could start from another geometry and
  conformer pool from run to run. (#29)
- **Web results of QM/MM jobs** were read with a process-wide QM region that another thread reading
  another job's result could reset mid-read (the whole system then perceived as one molecule). (#29)
- **Orbitals of a whole QM/MM system froze the web app.** The 3D viewer asks for the orbitals (and, with
  Fragments on, each molecule's orbitals) of the geometry it shows; for a protein system that meant xtb on all
  3,951 atoms (it crashed after 3 s) and Lewis structures of the protein's fragments tried charge by charge for
  minutes, holding the browser's connections so every other page waited. `/api/orbitals` and
  `/api/fragment-orbitals` now refuse a whole QM/MM system at once.
- **Parallel workers** (`_fork_map`): a worker OOM-killed mid-run no longer leaves its siblings' own workers
  orphaned for good (each forked worker now dies with its parent, on Linux), and forked workers let go of the
  parent's multiprocessing resource tracker. Together these hung a finished `discovery expand` with GPU
  steering for 6 hours: Python waits for that tracker at exit, and the orphans kept it alive.

- **Explorer**: labelling a steering level (which saved single points match it) no longer loads an ML
  potential's model; it did, putting CUDA in the explorer's own process, and every later parallel step ran
  serially. ML levels' labels now name their model. `discovery expand` sets `SELLA_DISABLE_GPU=1` unless set:
  Sella's GPU eigensolves (>= 200 coordinates) had the same effect.

- **Channels**: mechanisms whose chosen atom numbering is the input's own share one path search; run once
  each, the copies wrote the same pair folder at once and failed (`OSError: Directory not empty`).

- **Network kinetics** (`mepd.discovery.kinetics.simulate`): rates spanning ~1e13 to ~1e-80 /s no longer stall
  the stiff solver for hours or create material through rounding (flux-form right-hand side).
- Explorer element tables come from RDKit, so Pd and other metals work in collide, free energies and the
  nanoreactor.
- **QM/MM TS searches with a caged environment ran on the whole protein**: with no environment atom free
  to relax (`qmmm_environment = "cage"`), optimizations and TS searches skipped the microiterations and
  gave Sella every atom (3,951 atoms: ~4 min a step). They now see the QM region alone, as in a relaxed
  environment.
- **FSM and FSM-TS crashed on a QM/MM system in a protein** ("cannot reshape array ... into shape (N,3)"):
  a mostly frozen system is interpolated as a small sub-system, and the geodesic smoother kept that
  sub-system's path, which FSM turned into whole-system nodes. The smoother now holds the whole system's
  path. FSM-TS used to fall back to NEB on every protein pair, and an NEB crashed when MSMEP split a branch.
- **QM/MM nanoreactor in a protein stalled after its first segment**: the live events were found over the
  whole system (bond detection and molecule labels over 3,900 protein and water atoms, the whole trajectory
  again after every segment). They are now found among the QM atoms (indices still the system's), at most
  every 30 s.
- **QM side-chain charge from the residue's state**: a protonated Asp (ASH) or Glu (GLH), neutral Lys or
  doubly protonated His in the QM region was counted with its name's usual charge.
- **One molecule with a metal centre no longer compares as two stereoisomers** (`mepd.compare_structures`,
  `same_molecule`, `connects`). RDKit's stereo tag on a metal (@SP, @TB, @OH) records which coordination
  polytope it fitted to the geometry, and for a fluxional centre that changed between two geometries of one
  molecule (IrCl4L as @TB6 in one, @OH7 in the other). The tag is now dropped when all of the centre's
  ligands are alike but at most one (MA_n, MA_nB), which have no stereoisomers; cis/trans and fac/mer
  centres keep it. In a 200-reaction Transition1x-TMC screen, 10 more reactions were kept and none fewer.
- **Alkali and heavier alkaline-earth cations are ions in bond perception** (Li, Na, K, Rb, Cs, Ca, Sr, Ba;
  `mepd.discovery.nanoreactor.perceive_bonds`, the nanoreactor's bond history, fragment cuts). Their Cordero
  radii made a K+ "bond" to every O within 3.1 A, so a reactor with KOMe glued urea, methoxide and methanol
  into one "unusual bonding" species and reported coordination changes as reactions. They now come out as
  their own ions (`[K+]`), always charged (K+ + MeO-, never two radicals). Be and Mg stay covalent. (#10)

- **g-xTB `extra_args` with a space no longer run silently in the gas phase.** xtb takes `"--alpb water"` given
  as one argument as an unknown flag, exits 0 and returns the gas-phase energy. `GXTBCalculator` and CREST's
  `extra_args` now split such entries into one argument per word. A g-xTB engine also refuses implicit-solvent
  flags (`--alpb`, `--gbsa`, `--cosmo`, `--cpcmx`, `--gbe`): g-xTB has no solvent parameters, so use a
  `[solvation]` table (GFN2-xTB solvation on top). GFN2-xTB through the same engine keeps them. (#11)

- **An uploaded ion pair splits into ions, not two radicals** (`mepd/web/compose.py`). Without charges, the
  molecules of a split complex were made neutral where they could be, so pyridinium trifluoroacetate came out
  as two radicals. When a closed-shell structure splits into radicals, GFN2-xTB partial charges (when xtb is
  installed) now decide each molecule's charge, as in the nanoreactor. (#14)

- **Nanoreactor (xtb/g-xTB MD): a reactor no longer falls apart into atoms when xtb's SCC breaks down.**
  xtb's MD goes on after a failed SCC with zero energy and zero forces (every later step fails too, and so
  does every later segment, from the broken charges in `xtbrestart`), so the atoms fly off in straight lines;
  an SCC that lands on a wrong solution gives a jump of tens of Eh, a kick to ~10^4 K, "MD is unstable", and
  every later segment restarts from those velocities. Seen with a ketosteroid isomerase active site (1OH0,
  QM: the steroid + Tyr16/Asp40/Tyr57/Asp103, charge -2) at 3000 K: atoms after 0.3 ps, no products. Now
  such a run is cut at its last good frame (zero energy, a jump of more than 1 Eh between frames, or an
  unstable stop) and the segment goes on from there with a fresh SCC guess and new velocities at the
  temperature; a segment that breaks down 6 times keeps its good frames and the next starts from the last
  of them, and the piston closes 15% less far from then on (each time: a reactor squeezed past what xtb can
  converge is squeezed less rather than failing the expansion; 1OH0 at compress = 0.5 failed with "xtb's MD
  broke down 6 times in each of 3 segments in a row"). If 3 segments in a row still get nowhere, the MD ends
  early and the trajectory so far is analyzed. The job log says each of these.

- **Nanoreactor on a QM/MM system (QM region in vacuum): the QM region's side chains stay anchored.** The
  link H (where the protein's backbone was) and the QM atoms they cap (CB) are held at their distances to
  each other (xtb `$constrain`), and the piston pushes only the molecules without an anchor (the substrate,
  into the residues), the anchored ones kept inside the wide wall. Before, nothing held the residues: in the
  hot MD they drifted off and lost their caps (1OH0 at 2500 K: the anchor frame moved 3-6 Å and CB-H
  bonds broke, 27 of 29 reactor states torn; now within 1 Å, caps kept, no xtb breakdowns). Generator option
  `anchors` (0-based atoms of the QM model, `none` for none) overrides it. The wall's atoms go one
  contiguous range per sphere line: conda-forge's xtb 6.7.1 (the Docker image's) aborts with "free():
  invalid pointer" on a comma in a `$wall` atom list, which failed the first version of this on the server.

- **QM/MM nanoreactor (`embedded=true`): hours faster.** After each MD segment the live events were
  perceived over the whole system (protein and water included), re-reading every segment so far: hours per
  segment for a protein. They are now found among the QM atoms only (indices still the system's), each
  segment read once. The products step reads the QM atoms, and whole frames only for products. The MD's
  xtb SCC is smeared at the reactor's electronic temperature (3000 K) from the start and starts from the
  previous step's charges (0.26 → 0.17 s per step on 1OH0, and no 300 K SCC that fails first); a step whose
  energy jumps is redone from scratch.

- **GFN2-/GFN1-xTB through the xtb program (`engine_name = "xtb"`, QM/MM low levels): an SCC that does
  not converge is retried** with Fermi smearing (`--etemp 1000`, then `3000`, 1000 iterations), as the g-xTB
  engine already did. Before, one such geometry (e.g. a bond breaking in a 3000 K QM/MM nanoreactor) ended the
  whole run. Its errors now name the method that ran (they said "GFN-FF" for GFN2 runs too).

- **`mepd.find_ts` without `fmax`/`maxiter` used the engine's optimizer default** (0.01 eV/Å for the
  ASE engines; mepd#6), looser than `mepd ts` (`TSInputs`: 0.001 eV/Å, 1000 steps), at which soft modes read
  as extra imaginary frequencies. It now defaults to `mepd ts`'s values, which `mepd force`, the substituent
  screen and the solvent tools inherit. Through QCCompute this means geomeTRIC's `convergence_gmax`
  1.94e-5 Hartree/bohr, tighter (and slower) than geomeTRIC's own default. A given value wins; an engine
  whose `compute_transition_state` takes no `keywords` is called as before. (`mepd ts` itself, the frequency
  check and minimized IRC ends were already on `develop` from the checked-TS work.)

- **A `gxtb` symlink to the g-xTB 2.0.1 build ran GFN2-xTB** (mepd#4). mepd left out `--gxtb` for any
  binary named `gxtb`, but the 2.0.1 release is an xtb 6.7.1 build that runs GFN2 without it (exit 0, no
  warning). The flag is now decided from the program (`mepd.programs.standalone_gxtb`, which reads
  `--version` once per binary), in the engine, orbitals, nanoreactor and solvation. A run meant as g-xTB
  whose output reports a GFN Hamiltonian now raises instead of returning a GFN2 energy. `find_gxtb` also
  finds `~/.local/opt/xtb-gxtb-*/bin/xtb`. mepd's image passes `/opt/gxtb/bin/xtb` and was not affected.

- **QCCompute TS optimizations ignored their keywords** (mepd#5). `QCComputeEngine.compute_transition_state`
  never passed `keywords` on, so FSM-TS's `ts_fmax`/`ts_maxiter` and `mepd.find_ts(..., **keywords)` with
  ORCA, Psi4 or TeraChem ran geomeTRIC's default convergence. Keywords now reach geomeTRIC: `maxiter`
  (or `steps`), and ASE's `fmax` in eV/Å as `convergence_gmax` in Hartree/bohr (0.001 eV/Å → 1.94e-5);
  an explicit `convergence_gmax` wins. The default is still 1000 steps.

- **TeraChem frozen-atom optimizations froze nothing** (mepd#3). With `new_minimizer yes`, which mepd always
  sets, TeraChem ignores a `$constraints / atom N` group without an error; geomeTRIC reads
  `$constraint_freeze / xyz N,M` after an `end` line. QCCompute TeraChem optimizations with
  `frozen_atom_indices` now write that group (`$constraints` stays for `new_minimizer no`). A QM/MM `tc.in`
  may give frozen atoms either way; a constraint other than whole frozen atoms is rejected, no longer dropped.

- **Memory of reading a finished search back** (`mepd/neb.py`, `mepd/TreeNode.py`, `mepd/cli_common.py`,
  `mepd/discovery/cli_expand.py`). Collecting TS guesses after the path searches reloaded every pair tree with
  its whole written history, building a bond graph for every node of every string: 5.8 GiB for one long
  22-atom search (9,621 strings), only to use each leaf's last string. `TreeNode.read_from_disk(ends_only=True)`
  and `NEB.read_from_disk(ends_only=True)` read just each search's first and last string; the TS-guess
  readers use it (same guesses, 0.3 GiB, under a second instead of 82 s).
- **Memory of a g-xTB search** (`mepd/engines/_sella.py`, `mepd/pathminimizers/gsm.py`). Sella imported torch
  (~400 MiB) only to look for a CUDA GPU; with no GPU visible (no `/dev/nvidia*`, or `SELLA_DISABLE_GPU=1`)
  Sella is now imported without it, and torch stays importable for anything else. GSM's history kept a
  molecular graph for every node of every live string (each gradient batch, the whole run: ~600 MiB on a
  20-node, 20-atom search); those snapshots now carry none, and the one a stopped search analyzes gets them
  back. Results are unchanged.

- Explorer element tables come from RDKit, so Pd and other metals work in collide, free energies and the
  nanoreactor.

- **geomeTRIC IRC gradients**: `mepd/irc_geometric.py` multiplied every gradient it handed geomeTRIC by
  Bohr→Å (0.529), inconsistent with the energies. Affected IRCs of engines without their own (QCCompute) and
  `mepd discovery`'s geomeTRIC IRC; g-xTB, ASE, MLIP and FAIR-Chem engines use Sella's IRC and were not affected.

- **A multi-step result was drawn as parallel channels from reactant to product**, although each IRC joins
  only neighbours (start ⇌ intermediate, intermediate ⇌ end). The results overview now draws such a route as one
  chain, start → TS 1 → intermediate 1 → TS 2 → … → end. Its table lists each step from the species before it,
  with that step's own barrier and the route's hardest step. This covers TS searches whose IRC-verified route has
  several steps, channel searches with only multi-step routes (a picker when there are several), and unverified
  paths that split into pieces. An IRC that reaches an intermediate is no longer listed as a channel of a
  one-step result either. The results carry the ordered route (`routes`), and cached results are rebuilt.
- **Orbital phase flipped from frame to frame.** An orbital's sign is arbitrary and each SCF picks its own,
  so the blue and red lobes swapped along a path (16 of 40 neighbouring IRC frames for the HOMO). Each
  frame is now drawn with the sign that makes its overlap with the frame before it positive (sampled
  around every atom in both grids), carried along the path from its first frame; a running calculation's
  frames against the last one drawn. As drawn: 0 flips.
- **A flaky reactor test failed a deploy.** The interactive reactor packs its molecules from a clock-based
  seed, and from 2 packings in 12 the H atoms of `test_reaction_events_are_found_as_the_nanoreactor_finds_them`
  never met within its 15 s. `sandbox.start` takes a `seed`; the test uses a fixed one (1.8 s, 6 of 6).
- **Orbitals while playing an IRC.** IRC frames have their rigid motion taken out, so they never matched
  the IRC's own SCFs and each frame waited for a single point (2 of 40 frames shown with their own
  orbitals). Kept SCFs now match a frame turned and moved (Kabsch fit), and the orbitals are evaluated in
  the frame's orientation (same energies and atom shares as a single point on it); with orbitals shown,
  a path's frames load in the background, so playback draws each frame's own (40 of 40). A finished
  job's result frames (TS, IRC, path) get their orbitals built right away and kept on disk
  (`jobs/<id>/orbitals/built/`), and the viewer loads 4 at once: all 41 IRC frames in ~0.5 s
  (~5 ms a frame on the server).
- **Live orbitals vanished with every chain update.** A live view reloads the geometry on each update,
  which cleared the orbital surface, and a result that arrived after the chain had moved on was never
  drawn. The surface is now redrawn after every reload, and while following, the newest orbitals stay
  drawn until the next frame's arrive (on screen in 60 of 60 samples over 30 s of a running TS search).
- **Design: Add molecule on empty space.** With Add molecule picked (e.g. AlCl3), a click on an empty
  canvas dropped a carbon (methane) instead; it now puts the chosen molecule there, and a click on empty
  space next to an existing design adds it at that spot (`place` edit with `point` and no `atom`), as Add
  atom does; clicking an atom still puts it next to that atom. The hints say empty space first.
- **A reaction's Report (.html) / Data (.zip) could leave out its energies and paths.** With ends that have
  no energies at one level of theory (e.g. added from SMILES and never optimized; every edge with no reaction),
  the diagram said "No energies"; it now uses the search's own (its reactant at 0, its path's end). A search
  that found no TS joining the ends is shown as its path top ("no TS found"), with the path in 3D and as
  `path_*.xyz`, never as a TS; with Sample more paths added, its off-target saddles were taken for the route.
  An edge added from a search's page (Add to graph) now reports that IRC or path, and every TS search channel
  carries the path it searched. The export is also on a TS search's or channel search's result page, next to
  All files (.zip); a search on no edge exports on its own.
- **An interactive reactor outlived its server**: a web server that was killed (SIGKILL, `fuser -k`) left its
  reactors' GFN2-xTB dynamics running at a full CPU each, with no one to stop them, for days. A reactor now
  exits with its server, as the result-parsing workers already did.
- **Reactor reaction ends were read as ions**: "H + OH" was stored and drawn as `[H+].[OH-]`, because the complex
  was read as one geometry. A complex now takes its molecules' SMILES. **A lone H atom was read as H2** (`[HH]`);
  one-atom structures are now perceived as a bare atom or ion. Existing workspaces are repaired when loaded.
- **Reactor story: a barrier search that found no transition state offered "Find its barrier" again**, as if
  it had never run. It now says "No transition state found" with a link to the search. "See them in
  Explore" moved from below every reaction card to the top, and it selects those reactions.

- **mepd failed to import with qcconst 0.3** (`KeyError: 'Hartree energy'` in `mepd.engines.engine`), which
  any install without uv.lock got: qcconst 0.3 renamed its CODATA keys and is deprecated (renamed qcref).
  mepd now depends on **qcref** (>=0.3) instead of qcconst and reads the new key names; constants are unchanged.

- **A charged reaction's channels were classified as neutral when `--charge` was not given**: the TS and IRC
  files read back for classification took charge 0 and multiplicity 1 instead of the endpoints' own.

- **Reaction channels no longer crash when a path search ended without energies** (e.g. g-xTB's SCF failed on
  it): that leaf is skipped with a note, and the other leaves are still analyzed. It cost NEB its result on one
  benchmark reaction.
- **Geodesic interpolation ran on Bohr coordinates with Angstrom parameters** (since the first mepd import).
  Its covalent radii, 3 A pair cutoff, 1.8 A bonded threshold and nudges are Angstrom, but `run_geodesic` passed
  mepd's Bohr coordinates. Every bond read as 1.9x stretched (C-H w = 0.2 instead of ~1), the pair cutoff acted as
  1.6 A, and about half the atom pairs (those defining bond angles) were missing, so some motions cost nothing in
  the metric. `run_geodesic` now converts to Angstrom and back. On 30 benchmark reactions the 12-image
  geodesic's highest g-xTB energy is lower in 23 (median -22 kcal/mol; two old paths reached 2400 and 4000
  kcal/mol). This changes every geodesic path (NEB/FNEB/MSMEP starting paths, GSM seeding): results from
  earlier versions that used geodesic interpolation should be regenerated.
- Retrosynthesis with building blocks "Automatic" plus your own file failed (`--stock auto` was not a stock);
  `mepd retro plan --stock auto` now means the default stocks.
- Help text: explicit solvent's point-charge embedding works with xTB, Psi4 or TeraChem (not only Psi4);
  `mepd discovery vri-surface` described its axes wrongly; a comment in the CG optimizer named the wrong
  formula (it is Polak–Ribière+).
- Analyze › New reaction could add the same reaction twice.

- **Kinetics started from a whole complex as if it were one species** (the default starting mixture, taken from
  the latest nanoreactor run). A complex there now starts as its molecules, 1 M each (a molecule twice in it: 2 M).

- **Molecules packed into one geometry could come out bonded to each other** (`mepd.complexes.packed`: a
  reaction SMILES with several molecules, packed complexes). Packmol keeps them 2 Å apart, which is still bonding
  range for e.g. a bromide and a carbon; such a packing is now redone further apart. Seen only where Packmol is
  installed, as in the container image, where it failed the network-variants tests.
- **Network variants: a new group could land within bonding range of a neighbouring molecule** (a methyl 1.5 Å
  from CO2) and the frame then read as one molecule. A group is now turned about its bond whenever a new atom
  is within bonding range of an existing one, not only when closer than 1 Å.
- **The public demo showed no Interactive reactor.** The server has allowed it since the per-visitor limits
  (two at once, one per visitor), but Explore still hid its buttons, and the top bar's way back to it, in demo
  mode.
- A solvated engine (g-xTB + ALPB correction) ran one geometry optimization per core at once, ignoring the
  profile's **Calls at once** (`n_parallel`): a channels run minimizing its conformer pools started 24
  optimizations, each with a g-xTB and two xtb processes.
- Design lost the charge of a bare ion (Br⁻ loaded as a neutral Br atom), so swapping its element was refused
  as leaving an unpaired electron.
- `channels` reported one TS as two identical channels when its half-formed bonds confused snap-RMSD
  (Cl⁻ + CH₃Br): matching interatomic distances now count as the same TS, and results already on disk
  merge such duplicates when shown.
- **NEB stopped on a barrier that was still falling.** The TS-region stop (`ts_converged_stop`) checked only
  that the barrier moved less than `barrier_thre` since the last step; a band still relaxing drifts by less
  than that (0.07 kcal/mol a step on a KAIST pair) and stopped 25 kcal/mol high (114 vs 90 kcal/mol). The
  barrier must now also have moved under `ts_converged_window_thre` (0.5 kcal/mol) over the last
  `ts_converged_window` (50) steps.
- **Kinetics: "the kinetics did not integrate".** Runs failed or crawled at the top of the default
  250–650 K sweep, and some at room temperature (the CO2 + epoxide network at 298 K for 2 h). Causes: the
  per-step extents' rounding noise steered BDF's step size, and amounts were clipped at zero inside the rates.
  Now the extents don't steer the step, the rates use the raw amounts, and the solver is Radau, which finished
  400 of 400 random mixtures, temperatures and times on that network where BDF failed 12. A year-long run no
  longer ends a rounding error past its span.
- **IRC through Sella spun the molecule at the minimum.** Sella kept rotations in its Hessian, and noise made
  one negative, so the IRC stepped along it to its step limit (~720 frames of the whole system rotating). The
  curvature is now judged on vibrations only, and frames are aligned onto the previous one. The same g-xTB
  IRC takes 363 frames, not 1262.
- **`mepd retro plan --method aizynthfinder` found almost no routes.** mepd rewrote AiZynthFinder's
  `config.yml` with keys sorted alphabetically, which put the ring-breaking-only `ringbreaker` expansion
  policy first. `aizynthcli` used that policy, so most targets got no expansions; paracetamol, for example,
  gave 0 routes. mepd now keeps the config's order and passes `--policy uspto` (`mepd/retro/aizynth.py`).
  Paracetamol now gives 23 solved routes, led by acetic anhydride + 4-aminophenol.

### Known issues

- **With Sella, a g-xTB IRC often ends both branches in the same minimum.** In the qcopt comparison above, 27 of 99
  Sella IRCs (axtb backend) ended with both minimized ends at the same energy (within 0.1 kcal/mol): one branch
  stopped high on the surface and its minimization rolled into the other branch's valley (rxn_004), or both
  branches went down the same side (rxn_050, in an earlier run of this comparison). That is 27 of Sella's 47 IRCs
  that do not connect the reference reactant and product. qcopt's IRCs did this twice in 100. It also happens on
  main before this change (f8512aa, its own lock: rxn_004 and rxn_050 the same way), so it comes from mepd's Sella
  IRC path, not from the qc\* update. Sella's own IRC, run outside mepd with its defaults, connected 68 of these 100.

- **A new AiZynthFinder environment is broken.** `mepd retro setup --aizynthfinder` now installs
  pyarrow 26 (released 2026-10), which needs NumPy 2. AiZynthFinder's RDKit needs NumPy 1, so it fails to
  import. The image pins a working set; installs made outside the image are not yet pinned.
- **The image's GSM is upstream molecularGSM, not mepd's patched build.** `early_stop_on_minima` is
  unavailable: mepd warns and runs GSM to convergence.
- **GSM crashes on linear molecules.** HCN → HNC aborts with heap corruption (`munmap_chunk(): invalid
  pointer`) in GSM's exact-TS search, while nonlinear cases such as keto–enol converge. This is likely
  upstream GSM, but it has not been compared against a known-good build.
- **`tests/test_sandbox.py::test_reaction_events_are_found_as_the_nanoreactor_finds_them` is flaky.** It
  fails about 1 run in 3–4, both in and outside the image.
- **`tests/test_qmmm_web.py::test_adding_a_qmmm_result_to_explore_reads_only_its_qm_region` is flaky** under
  parallel runs (`-n 8`). It passed 5 of 5 times alone in the image.

