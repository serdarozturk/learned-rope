# Roadmap and scope

## How the system is split

1. **Learned material model (the ML part).** Learns how a short piece of rope (about one rope
   diameter long) responds to its local state: stretch, bending, twist, contact with an
   obstacle, loading rate, and its history (plastic strain, broken fibers). Outputs forces /
   energy, damage growth and break probability. Trained on synthetic data from the
   fiber-level reference simulator (`ml/rope_sim`).
2. **Real-time rod solver (browser, WebGPU).** Handles everything global: gravity, masses,
   swinging, throwing, collisions with poles and the ground, friction, vehicles, jumpers.
   Each segment asks the learned model how it responds.

Rule: a **local** behaviour (bending over a bar, cut fibers, rate effects, knots) is only
known to the model if it is in the training data; the model does not discover it. **Global**
scenarios (bungee, towing, wrapping around a pole) are not trained; they emerge from the
solver if the local behaviour is right, and they are used for **validation**.

## Scenarios

| Scenario | Where it comes from | In the training data? | Status |
| --- | --- | --- | --- |
| Tensile test to failure | local | yes | done (phase 1) |
| Rope bent over a bar / edge / sheave at different radii and wrap angles (strength loss with D/d, contact pressure) | local | **yes**: cylinder radius x wrap angle x tension | single pin, 180 deg: done (phase 2a, fitted bend term) |
| Rope over several bars: same-direction bends (U, L shapes) and reverse bending (S shape); bars closer than ~a lay length interact | local, but spans several contacts when the bars are close | **yes**: pin count, spacing (in lay lengths), bend direction | reference sim done (phase 2a, notes "Several bars"); U against S depends on rope type and spacing; no measured data to validate it (Feyrer, "Wire Ropes" still wanted) |
| A few fibers/wires cut (residual strength, where it breaks next) | local, damage state | **yes**: pre-cut fibers at varied fractions and positions | done: in the data and the model; the demo's cut-rope scene |
| Twist / torque (unlaying of twisted ropes under load) | local | no: twist is recorded, not imposed | open; the real-time chain carries no twist |
| Cyclic loading, hysteresis (energy loss; bungee oscillation decay) | local, history | **yes** | done: unloading and hysteresis of all four ropes in the data and the model |
| Fast / shock loading (snatch when towing, bungee catch) | local, rate | **yes** | rate and creep are closed-form rope-level terms (`time_effects.py`, decided 2026-12-16), inertia comes from the real-time solver; no fiber-level dynamic mode. Checked against measured drops (notes, literature) |
| Rope wrapped around a pole holds or slips (capstan friction) | global solver + local friction | partly: effective rope-on-surface friction | done: bars and poles with friction (`capstan_test`, `pole_scene`) |
| Throwing a rope at a pole: wraps or falls back, depending on weight and speed | global | no | done: the pole scene, by hand |
| Bungee jump with different body masses | global + hysteresis + rate | no | done: the bungee scene; no measured jump was found to check it |
| Vehicle towing a load on a slack rope; does the rope survive | global + rate + damage | no | done: the towing scene; no measured snatch to check it |
| Dragging, hanging weights, interactive grab | global | no | done |
| Wind / water drag | global external force | no | optional |

**External forces vs material effects.** Forces acting on the rope from outside (gravity,
wind and water drag, buoyancy, contact with bodies) belong to the solver: the material model
never sees them, only the strain and bending they cause. Effects that change the material
itself (loading rate, wetness, temperature) belong to the training data as inputs.
Wind drag: per segment, from the velocity relative to the air and the rope diameter
(cylinder drag). Wind-induced cable vibration ("singing") is out of scope.

Out of scope (could be added later): fatigue over many cycles, abrasion and wear,
UV/ageing, temperature, wet strength loss, long-term creep, knots (40-60 % strength loss;
a local scenario that could be added as training data), splices and terminations.
**Not a safety tool**: results must not be used to decide whether a real rope, bungee or
tow is safe.

## Decisions to make before generating the dataset

These fix the data format; changing them later means regenerating data and retraining.

1. **Coarse segment length** of the learned model: about one rope diameter. The fiber
   simulation is averaged (homogenised) onto these segments when recording data.
2. **Model inputs per coarse segment**: axial strain, two bending curvatures, twist,
   strain rate, contact (obstacle radius, normal force, wrap angle), history variables
   (plastic strain, max past strain, broken-fiber fraction and where in the cross-section).
3. **Model outputs**: axial force and bending/twisting moments (or an energy they derive
   from), damage increment, break probability (strength is random: predict a
   distribution, not a single number).
4. **One main model for all ropes and all scenarios** (decided 2026-12-12). It is a
   *conditioned* material model, not one model per rope or per scenario:
   - **Rope descriptor input**: construction family (learned embedding) plus physical
     parameters (diameter, lay angles, fiber modulus/strength, mass per metre). New products
     of a known family are interpolated; an unseen construction is not.
   - **Nondimensional inputs/outputs**: strain / break strain, force / break load,
     curvature x diameter. Forces span 50 N to 10 kN and strains 0.5 % to 300 %; without
     scaling one network would fit the large ropes and ignore the small ones.
   - **Energy-based**: the network outputs an elastic energy; forces and moments are its
     derivatives (autodiff). Plus a dissipation / damage law with the physical
     constraints built in (damage only grows, dissipated energy >= 0). This keeps the
     browser solver stable and lets one network serve very different materials.
   - **Explicit internal state** per segment (plastic strain, damage per cross-section
     sector, max past strain, hysteresis state): the network updates it each step. It is
     shown in the UI (damage heatmap, where it will break).
   - **Random strength latent** per segment, drawn when the rope is created, so breaks vary
     from rope to rope like real ones.
   - **Reserved input slots** for every feature on this roadmap (contact, rate, cut fibers,
     twist, later knots), zero until their data exists. The input layout then never changes.
   - **Shared trunk, light family heads** if one trunk underfits; still one weights file.
   - **Revised 2026-12-18: one network per rope for now.** With all four ropes, the shared
     network fitted every rope worse than its own network, also on training rows (nylon on
     pin 1.35 -> 1.8 %, two pins 2.1 -> 3.7 %, moment 3 -> 12 %); a larger per-rope batch share
     did not help (notes, "All four ropes"). With one product per family there is nothing to
     interpolate between yet, so separate networks lose nothing. The inputs stay
     nondimensional and the layout the same (family one-hot kept), so a shared trunk with
     family heads can come back when a family has several products. The browser still loads
     one weights file holding the four networks.
   - **Curriculum with replay**: train on tensile data for all families first, then add each
     scenario's data while keeping earlier data in the mix (fine-tuning on new data only
     would make the model forget the old behaviour).
   - Validation stays per family and per scenario even though the model is shared.
5. **Rate and hysteresis** must be in the material model before the dynamic data is made.
   Literature (Weller 2015, Leuthäusser 2015): rope energy loss is mostly friction-like and
   nearly frequency-independent, not viscous; model it as rate-independent hysteresis plus a
   smaller rate term.

Additions from the literature review ([literature.md](literature.md), design lessons table):
- Energy convex in the elastic strains and C²-smooth (softplus/SiLU); train on forces and
  stiffness as well as energy, so the real-time solver stays stable.
- Keep the tension-twist coupling of laid ropes (chirality); do not symmetrise it away.
- Damage softening needs a length scale tied to the segment length, otherwise failure
  depends on the discretisation.
- Random strength output: Weibull scale and shape conditioned on construction and damage,
  sampled once per segment with weakest-link length scaling.
- Generate data along loading paths (unload/reload, combined bend-twist-tension), not only
  single states; clamp inputs to the training range in the browser with an analytic fallback.
6. **Size budget**: the model runs per segment per substep in the browser. A 3-4 layer MLP of
   width 64-128 is cheap on WebGPU for thousands of segments; it can be larger than NeDO's
   48-wide network because ropes have far fewer degrees of freedom than cloth.
7. **Evaluation scheme: event-driven** (decided 2026-12-13 from the pilot). Evaluation count
   matters more than network size: a network call is ~100x a closed-form law, and a naive
   per-iteration call made the pilot's 80-segment rope take 556 ms per frame. At a fixed
   loading history the material is a cheap curve of the current deformation, so:
   - the network runs only when a segment's history changes meaningfully (new maximum
     strain, load reversal, later new damage or contact state) and writes a small table or
     the parameters of a cheap curve for that segment;
   - every substep interpolates it (as cheap as the classic law);
   - history changes are detected on low-pass filtered strains with a dead band relative to
     the family's strain scale: raw solver jitter otherwise reads as hundreds of reversals
     per second;
   - on WebGPU the same rule holds (one rebuild pass for the segments whose history changed,
     then cheap per-substep kernels). With more inputs (bending, twist) the table becomes a
     small per-segment fit or a linearisation around the current state; to be checked
     against direct evaluation, as in the pilot (identical results within 0.5 %).
   - The HUD warns when a segment leaves the trained range and lists the model's known gaps.

8. **What the dataset stores** (decided 2026-12-16, `ml/rope_sim/record.py`): rope-level fields
   on material planes one rope diameter apart (fiber points, centre, orientation, force,
   moment, tension per fiber) and per slab and fiber the utilisation, breaks and rest strain.
   Model inputs (items 2 and 3: strain, curvature, history, neighbourhood averages, coarser
   segments) are computed from these at training time, so changing them needs no new simulation.
   - Failure is split: the model predicts the fiber utilisation (load / mean strength), which
     is deterministic; the random strength is drawn on top. Fewer seeds are needed.
   - Contact line load comes from equilibrium (change of the force from plane to plane).
   - Rope diameter is not varied: the dimensionless quantities scale geometrically, except the
     size effect of the strength, which is analytic. Only the four calibrated ropes are
     simulated; lay and grade stay reserved descriptor slots. Imposed twist too.
   - The shock cord stops at 140 % strain. The browser must warn beyond that.

## Where the training data comes from, and how we trust it

The training set is **synthetic**, produced by our fiber-level simulator: real measurements
of every local state do not exist and would be far too few for training. The network is
only as good as the simulator, so trust is built in three layers:

1. **Calibration** of fiber materials and each product's mass to datasheets
   (`docs/calibration.md`): break load, elongation, load at given extension.
2. **Validation against published experiments**, one per local phenomenon, before its data
   is generated: bend-over-sheave strength loss vs D/d (wire rope and fibre rope
   literature, Cordage Institute), residual strength with broken wires, hysteresis loops
   of nylon and rubber, dynamic (shock) stiffness of nylon rope, shock cord load-extension
   curves. These are small sets of numbers and curves from papers, standards and
   datasheets, not big datasets.
3. **Numerical checks**: convergence in segment length, solver iterations and pull speed;
   different random seeds for the strength scatter.

The learned model is then checked against the simulator on held-out cases and on the
global validation scenarios (bungee drop, tow snatch, wrap around a pole) run at small
scale with the full fiber simulation.

## Order

1. Phase 1 (done): calibration to datasheets, hysteresis, internal dissipation measure.
   Phase 2-pilot (2026-12-13): throw-away end-to-end test of data -> training -> browser,
   axial only ([notes.md](notes.md)).
2. Phase 2a: reference simulator extensions: rigid obstacles (cylinders, edges) with
   friction, pre-cut fibers, imposed twist, unloading and cyclic loading, real-mass
   dynamic mode, rate-dependent and hysteretic materials (then creep).
   Done so far: single pin bend, cut fibers, protected ends + correlated fiber strength,
   quasi-static pull speed rule, solver iterations for stiff ropes, recalibration
   (notes.md), cut tests at the QS speed, several pins incl. reverse bending, rate and
   creep (as rope-level terms, no simulation). Imposed twist is still open.
   **Phase 2c:** shock cord only up to 142 % strain. Cases to 175 % were generated 2026-12-23/24 and a new model
   trained on them; it rounded off the sheath lock and was not taken over (notes, "Shock cord to 175 %: training").
   **Frozen 2026-12-25:** phases 1-4 are done; model and solver change only for a visible error.
3. Phase 2b: validate each extension against published data (targets with sources in
   [literature.md](literature.md)).
4. Phase 2c: decide the items in "Decisions" and generate the dataset
   (homogenised to coarse segments, many seeds and parameters). Done: four ropes, the
   full set plus near-break cycles (`ml/scripts/dataset.py`, notes.md).
5. Phase 3: train the material model (PyTorch), export weights to the browser format.
   Done: model v14, 2026-12-23 (nylon v14, polyester v12, steel and shock cord v13);
   remaining gaps are listed as known limits in notes.md ("Open items").
6. Phase 4: WebGPU rod solver with the learned material; interactive scenarios
   (grab, drag, hang weights, throw at a pole, bungee, towing, cut fibers) and a
   side-by-side comparison with the classical model.
   Done (2026-12-21): the chain on the GPU, the same as the CPU chain; grab and drag, hanging
   weights, two posts, bars with friction and bend loss, the four-rope compare and drop scenes,
   the classic / learned scene with repeated drops, cut fibers (break load of the cut
   section from the model), a vertical pole to wind the rope round, and towing (three ropes
   snatching blocks behind a vehicle). Done (2026-12-22): the bungee jump, with the frozen model;
   it stays below the strain the shock cord was trained to, so open item 1 did not block it.
7. Phase 5 (later, after phase 4; added 2026-12-13): **nets and knotted structures** (e.g. a
   fishing net). The rope material model is reused for every mesh bar. New parts:
   - a learned knot model from fiber-level simulations of single knots and net joints
     (stiffness, slip, tightening, strength: knots usually break first, knot efficiency
     ~50-85 % of the straight rope, [literature.md](literature.md));
   - a solver for a graph of ropes (several segments meet at a joint), not only a chain;
     the phase 4 WebGPU solver should be designed for it;
   - contact: done for a rope with itself (`Chain.selfContacts`; an overhand knot holds with segments
     of about one diameter) and between different ropes (`demo/rope/ropeContacts.ts`), both
     2026-12-23; between weights with their masses 2026-12-24. Open: free objects
     caught in the net.
   A homogenised cloth-like net (as in three-drape) is the cheaper alternative but cannot
   show single meshes breaking.
