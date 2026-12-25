# Notes

A working log in the order things were done: later sections correct earlier ones, and numbers in an early section may be out of date.
The current state is in the [README](../README.md) and under "Open items".

Scope, scenario list and the model design decisions: [roadmap.md](roadmap.md).

## Phase 2a: bending over a pin, cut fibers (2026-12-13)

Code: `rope_sim/bend.py`, `rope_sim/damage.py`, `scripts/bend.py`, `scripts/cut.py`; solver
additions: rigid pin contact with Coulomb friction (`solve_pin`), clamps driven along an
analytic wrap (`wrap_map`, `drive_wrap`, `drive_clamp_quats`), fiber curvature
(`segment_curvature`) and a fiber bending term in the break test. Figures: `docs/bend.png`,
`docs/cut.png`.

### Bend-over-pin test

The straight specimen is wrapped 180 deg around a fixed pin (diameter D, steel-like friction
mu = 0.2) by turning both clamps along the wrap, then the pin is pulled until the U breaks.
Efficiency = peak / (2 x straight break of the same specimen, same seed, same Weibull
strengths). Leg tension is read on cut planes in the middle of each leg. Check: after the
rupture the rope slides over the pin with a leg tension ratio of 1.874 = e^(0.2 pi), the
capstan equation.

**First result: no bend loss without a bending term.** With the break test on the axial
strain only, efficiency stayed at 0.87-1.0 at every D/d (the first breaks were mostly in the
legs, weakest link). The axial strain does not see the extra strain at the fiber surface of a
wire bent around a pin, which is the main mechanism of the bend loss of wire rope.

**Bending term (phenomenological, FITTED).** A segment also breaks when the elastic law at
`axial elastic strain + bend_factor * r * |change of curvature|` reaches its break stress
(`Material.bend_factor`; r = fiber radius; curvature change from the Darboux quaternion,
the larger of the segment's two pairs). Notes on the form:
* In strain units (first try) the term acted as a switch on steel: the flat post-yield
  curve meant a small extra strain either did nothing or broke the wire while it was being
  wrapped. Through the elastic law (stress) it is smooth.
* The change of curvature also counts a helical fiber straightening under straight
  tension. That cost 13 % of the straight break of the nylon rope and 27 % of the shock cord.
  Counting only an increase of curvature was tried: still -7 % / -23 %, and worse D/d
  curves. Kept the full change; the nylon break strain was refitted with it on
  (0.23 -> 0.245, back to 8.2 kN) and the shock-cord sheath has no bending term (no bend data
  to fit; its fine braid bends sharply as it locks onto the core).
* Fitted: steel 0.02, nylon 0.9, polyester (filament and spun) 0.45.

**Targets** (efficiency vs D/d, see also docs/literature.md):

| Source | Rope | D/d 1 | 2 | 3 | 4 | 5 | 8 | Strength |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WRTB / Horigome & Endo 2016 eq. 1, 1 - 0.5/sqrt(D/d) | wire rope | 0.50 | 0.65 | | 0.75 | | 0.83 | medium (handbook curve) |
| Horigome & Endo 2016 fit, 1 - 0.585 (D/d)^-0.669 | HMPE, PBO braid 2 mm, measured D/d 3-50, 3 samples | (0.41, knot) | 0.63 | 0.70 | 0.77 | 0.80 | 0.85 | medium (peer reviewed) |
| Cortland Plasma sling table (CI_TL_004, 2025), basket hitch | HMPE 12-strand | 0.65 | 0.725 | 0.75 | | 0.80 | 0.825 | medium (manufacturer design table) |
| Hartter 2004 (OSU MSc thesis), eye over pin D/d 0.8-1.1 | HMPE 12-strand, 10 samples | >= 0.41-0.49 | | | | | | lower bound (most broke at the splice) |
| Samson via Hartter 2004 | synthetic | ~0.50 | ~0.65 | | | | | weak ("personal contact", unpublished) |

Used as targets: wire rope the WRTB curve; fibre rope a band 0.45-0.65 at D/d 1, then
0.63-0.73 / ~0.77 / 0.83-0.85 at D/d 2 / 4 / 8. All fibre-rope sources are HMPE; polyester
and nylon inherit them (a material uncertainty we cannot remove without their own data).

**Result** (two seeds each, efficiency):

| Rope | D/d 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| target, fibre rope | 0.45-0.65 | 0.63-0.73 | ~0.77 | 0.83-0.85 |
| 8 mm polyester 8-plait | 0.55 / 0.58 | 0.76 / 0.77 | 0.75 / 0.76 | 0.90 / 0.85 |
| 6 mm nylon 3-strand | 0.56 / 0.56 | 0.60 / 0.59 | 0.79 / 0.77 | (0.93 / 0.98)* |
| target, wire rope | 0.50 | 0.65 | 0.75 | 0.83 |
| 5 mm 1x7 steel strand | 0.68 / 0.61 | 0.68 / 0.69 | 0.65 / 0.63 | 0.85 / 0.81 |

\* nylon at D/d 8: some first breaks at the clamps; the specimen (0.2 m) is too short for
that pin, not a valid point.

* Polyester: inside the band or within 0.05 of it at every D/d.
* Nylon: in the band at D/d 1 and 4, ~0.05 low at D/d 2. One factor does not fit the
  curve shape exactly.
* Steel: right at D/d 2 and 8, too strong at D/d 1 (0.65 vs 0.50) and too weak at D/d 4
  (0.64 vs 0.75). At D/d 1 one seed had its first breaks in the legs, i.e. the pin region
  was shielded (pin friction, and the 1x7 strand is only 3 wires deep over a pin of its own
  diameter). OPEN: the bend term is too crude for the shape of the wire-rope curve.
* Straight calibration with the bend term on (docs/calibration.md): steel 21.97 kN (-2 %),
  nylon 8.16 kN (-2 %, elongation at 50 % 18.5 %), polyester 9.34 kN (+7 %, unchanged),
  shock cord 54 N at 100 % (in 48-70 N), peak 2.98 kN (was 3.19).
* Run time ~30 s per bend test (steel, polyester), ~3.5 min for nylon at D/d 1-2.

### Cut fibers

Fibers are cut by marking the mid-length segment broken before the test (same specimen and
seed as the intact test). Residual = peak / intact peak.

| Case | Residual | Remaining area |
| --- | --- | --- |
| steel, 1 outer wire | 0.82 | 0.86 |
| steel, 2 adjacent outer wires | 0.69 | 0.71 |
| steel, 3 adjacent outer wires | 0.54 | 0.57 |
| steel, centre wire | 0.86 | 0.86 |
| nylon 3-strand (0.6 m), 1 yarn / 3 yarns / 1 strand of 3 | 1.02 / 0.99 / 0.98 | 0.95 / 0.86 / 0.67 |
| polyester 8-plait (0.6 m), 1 / 2 cover strands | 1.01 / 1.02 | 0.92 / 0.85 |

* Steel: the residual follows the lost area, slightly below it, as expected for a strand
  with broken wires; the cut outer wire is back to 90 % of its load within 6-28 mm (a
  fraction of the lay) through friction. The cut centre wire does not recover over the
  0.3 m specimen.
* Fibre ropes: NOT VALID. A whole strand of 3 cut should leave at most ~2/3 of the
  strength; the simulation keeps ~1.0 (0.83 on a 0.2 m specimen). Likely cause: the
  per-segment Weibull strengths (m = 15): the overloaded zone next to the cut is short, and
  a short zone is much stronger than the whole fiber (600 segments: 1.5x on average), which
  hides the overload. Real data for comparison: polyester rope with 1 / 3 / 5 of 9
  sub-ropes cut kept ~83 / 45 / 27 % (BSEE, docs/literature.md), i.e. a loss larger than
  the lost area. OPEN: needs a strength model with a correlation length along the fiber
  (strength varying over ~a lay length, not per segment) before cut-fiber data are used.
* The polyester cover carries little load in this model (filament core + spun cover), so
  cover cuts hardly matter here.

### Sources added

Horigome & Endo 2016 (Advanced Robotics 30(3) 206-217, DOI 10.1080/01691864.2015.1102649;
author version at T2R2), Hartter 2004 (MSc thesis, Oregon State University, "Investigation
of synthetic rope end connections and terminations in timber harvesting applications"),
Cortland CI_TL_004_0825 (Plasma sling ratings). The "Chou et al. 2002" figures quoted by
Hartter are a personal communication from Samson, not a publication. prEN 10138-3:
deflected tensile test (20 deg over a mandrel) limit "D <= 28 %" reported for 7-wire strand,
NOT verified (draft text not accessible); a pass/fail check at most.

### Cut-fiber diagnosis: the clamps, not the strength statistics (after the commit above)

6 mm nylon, 0.6 m, one whole strand of 3 cut at mid length (a one-off
script; peak force, first breaks):

| Strength model | Intact | One strand cut | Where it breaks |
| --- | --- | --- | --- |
| per segment, Weibull m 15 (current) | 8.95 kN | 8.74 kN | spread, many at the clamp edges |
| no scatter (m 200) | 5.00 kN | 5.16 kN | clamp edges only |
| correlated, one draw per 26 mm (one lay) | 5.50 kN | 5.43 kN | clamp edges |
| correlated, one draw per 80 mm | 5.31 kN | 5.41 kN | clamp edges |

* The cut never governs: the rigid clamps concentrate strain at their edges (the fibers
  are held in their helical position and cannot follow the strands tightening in the free
  length) by more than the 1.5x overload of the two strands left at the cut.
* With per-segment strengths this is hidden: a zone of a few segments is ~1.4x stronger
  than a whole fiber (weakest-link scaling down to 1 mm), so both the clamp edges and the
  cut zone survive. The datasheet calibration (8.3 kN) was fitted on top of that.
* Making the strength correlated over a lay or more (`Material.strength_length`, added,
  default 0 = unchanged) exposes the clamps: -40 % straight strength, all breaks at the
  clamp edges. A real spliced or wrapped termination costs ~10-15 %.
* Secondary: the damping towards the homogeneous-stretch velocity field (quasi-static
  tests) gives a cut strand a fictitious load path; with full damping ~1 kN of the load
  near the cut is not carried by the fibers crossing it. A tenth of the damping removed it
  but made the force signal noisy.

So the fix for cut fibers (and for strength statistics generally) is the termination model:
clamps that grip gradually, like a splice or a capstan wrap, then correlated strengths,
then a recalibration of all four products.

### Termination: protected ends (after the diagnosis above)

Tried and dropped:

* Springs tying the fibers next to the clamp to the moving clamp frame, stiffer towards
  the clamp (shear lag). The force balance did not close: on the moving side the springs
  applied ~10 kN more than the fibers carried, with no momentum change, so some internal
  force in that zone is not momentum-conserving. Not found in reasonable time.
* A splice-like zone whose fibers stiffen towards the clamp (x4, x8). The stiff ends threw
  the start of the pull off (negative clamp force, strain piling up where the zone ends).

Kept (`SimConfig.grip_len`, default 0 = unchanged): **protected ends**, the usual "tabs" of
material test simulations. Fibers within grip_len of a clamp cannot break; nothing else
changes, so all forces stay internal and the clamp force is the rope force (checked: rigid
clamp, top clamp = bottom clamp = axial fiber tension at five planes within 2 %).
Termination strength (splices, knots) belongs to phase 5.

6 mm nylon, 0.6 m, strength correlated over 26 mm (one draw per lay):

| | Rigid clamp | Protected 3 cm | Protected 6 cm |
| --- | --- | --- | --- |
| Intact peak | 5.5 kN, breaks at the clamp edges | 9.3 kN, breaks in the free length | 9.9 kN (internal damping) |
| One strand cut | 5.4 kN | 9.4 kN | 10.0 kN |

The free-length strength (9.3 kN) is 11 % above the datasheet (8.34 kN), which is measured
with spliced eyes: a splice typically costs 10-15 %. So "protected ends + correlated
strength" reproduces the datasheet without refitting, if the datasheet is read as the
spliced strength. Not adopted as default yet (would need the full recalibration).

**Still wrong: a cut strand costs nothing.** With one of three strands cut at mid length,
the two others would have to carry 1.5x their intact share at the cut, yet the peak is the
intact one, and the first breaks are next to the cut. The cut strand picks its load back
up within millimetres (earlier diagnosis: 40 % of its share within 4 mm of the cut), far
faster than capstan friction allows (recovery length 1/(mu * kappa) ~ 4-6 cm for this lay).
Suspects, to check next: the bend-twist constraint across the cut segment (links the
quaternions of the two cut ends), cut ends held in their helical place by the contacts
(a real cut strand unlays), the contact friction at high radial pressure.

Damping: `SimConfig.rel_damp` adds an internal, momentum-conserving damping of segment
relative velocities; `abs_damp_scale` scales the damping towards the reference velocity
field. Internal damping alone leaves the low axial modes undamped (plane forces at the
peak frame scattered 0.06-4.5 kN), so the default stays the reference-field damping.

### Pull speed: the cut strand was fine, the test was not quasi-static

Measuring the axial tension per strand along the rope (cut at mid length, protected ends
3 cm) showed the cut itself behaves: the cut strand carries nothing at the cut and only
~15 % of its share 6 cm away. But at the old speed the clamp read 4.45 kN while the fibers
across the rope carried 3.4 kN, and near the peak, with fibers breaking next to the cut, the
section carried 0.25 kN while the clamp still read 8 kN. The load went through inertia and
the damping force: with mass scaling the slowest axial wave speed is only 1.9 m/s (nylon),
and the pull was at 10 % of it.

6 mm nylon, 0.6 m, protected ends 3 cm, strength correlated over 26 mm, damping 0.25 x the
reference-field damping + internal damping 0.1 (one seed):

| Pull speed / slowest wave speed | 0.1 (old) | 0.05 | 0.025 | 0.0125 | 0.006 |
| --- | --- | --- | --- | --- | --- |
| Intact | 9.3 kN | 8.92 | 8.52 | 7.98 | 7.86 |
| One of 3 strands cut | 9.4 | - | 5.76 | 4.34 | - |
| Cut / intact | 1.01 | - | 0.68 | **0.54** | - |

* Converged within 1.5 % at 0.0125; the clamp force equals the axial fiber tension across
  the rope within 1-5 % there. Without the reference-field damping (internal only) the
  peak is 5 % higher and the clamp-section gap 8 % (undamped low axial modes).
* With one strand of three cut the rope keeps 54 %, below the remaining area (67 %),
  like the BSEE polyester tests (loss larger than the area).
* `tensile.QS_SPEED = 0.0125` and `QS_CFG` (damping above) are now the default of every
  pull test; the number of substeps follows from the slowest wave speed (at least 96 000).
  Cost at 25 cm: nylon and shock cord ~3.2x the old run time, polyester and steel unchanged.
* **Every calibration so far ran at 0.1 and is biased** (nylon strength ~15 % too high).
  The bend tests and cyclic tests have their own speeds and need the same check.

### Recalibration at the quasi-static speed (no parameter changed)

25 cm specimens, protected ends 3 cm, strength correlated over a lay length (`products._correlate`),
break load = mean of 2 seeds. On 25 cm nylon the rule's speed and half of it differ less than
the seed scatter (8.85 / 8.94 kN mean). Fibre-rope datasheet loads are measured with spliced
eyes, so the free-length strength is compared with datasheet / splice efficiency 0.85-1.0
(`products.SPLICE_EFF`; weak sources: commercial guidance 85-95 %, Milne & McLaren 2006:
63-100 % for 3-strand polyester eye splices; knots 60-76 %).

| Product | Target | Simulation | |
| --- | --- | --- | --- |
| Steel guy strand 5 mm | min 22.5 kN | 21.8 kN (22.0 / 21.6) | 3 % below the guaranteed minimum |
| Nylon 6 mm | free length 8.34-9.81 kN | 9.05 kN (9.21 / 8.90) | inside; 18.6 % at 50 % load (~20 %) |
| Polyester 8 mm | free length 8.70-10.2 kN | 8.49 kN (7.72 / 9.26) | 2 % below, seed scatter +-9 % |
| Shock cord 8 mm | 48-70 N at 100 % | 48 N | inside (lower edge) |

No parameter was refitted: the misses are within the seed scatter (polyester) or small
(steel). Full table in docs/calibration.md.

### Bend factors at QS speed

Bend and cyclic tests now use `QS_SPEED`/`QS_CFG` too (pin and clamp speed from the slowest
wave speed). With the phase-2a bend factors the fibre ropes came out far too weak over the
pin (nylon 0.19 / 0.29 / 0.40 / 0.60 at D/d 1 / 2 / 4 / 8): those factors were fitted at the
old speed, whose fake strength hid part of the bend damage. Refit (2 seeds each, mean):

| D/d | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Fibre rope target | 0.45-0.65 | 0.63-0.73 | ~0.77 | 0.83-0.85 |
| Nylon, factor 0.2 / 0.45 / **0.55** / 0.6 / 0.9 | 0.90 / 0.51 / **0.37** / 0.33 / 0.19 | 0.95 / 0.77 / **0.61** / 0.57 / 0.29 | 1.01 / 0.91 / **0.74** / 0.71 / 0.40 | 1.03 / 1.04 / **0.87** / 0.83 / 0.58 |
| Polyester, factor 0.1 / **0.25** / 0.45 | 0.72 / **0.60** / 0.39 | 0.91 / **0.75** / 0.50 | 0.94 / **0.75** / 0.53 | 0.98 / **0.93** / 0.67 |
| Wire rope target | 0.50 | 0.65 | 0.75 | 0.83 |
| Steel, factor 0.02 (unchanged) | 0.49 | 0.64 | 0.71 | 0.75 |

* Chosen: nylon 0.55 (D/d 1 8 points under the band, the rest within 2-4 points),
  polyester 0.25 (D/d 8 8 points high). The response to the factor is steep and nonlinear;
  one factor does not fit both ends of the nylon curve.
* Steel now follows the wire-rope curve shape (was too strong at D/d 1, too weak at 4).
* Straight break with the new factors (calibration, 2 seeds): nylon 9.40 kN (band
  8.34-9.81, 19.2 % at 50 % load), polyester 8.57 kN (band from 8.70).
* Nylon bedding-in (Weller protocol, 25 cm): Krd 4.5-4.8 (~4.9), set 6.5 % (5.8 %), no
  broken fibers. Shock cord loops: 16-19 % loss per cycle (~15 %).

### Shock cord 6 mm: the clamp reading, not the cord

At the QS speed the 6 mm shock cord read 0-10 N at the clamp up to 100 % extension, with
swings to -35 N (target 27-40 N). The cord itself is fine: no fiber breaks, and the axial
fiber tension across three planes is smooth and equal (core 8.7 / 14.5 / 19.7 / 24 / 27 N at
20 / 40 / 60 / 80 / 100 %, sheath a few N). The clamp force is the mean over the frame's
substeps of the elastic force of the segments entering the moving clamp; at the end of a
frame those segments carry the same 17 N as the mid section, but within the frame the fine
sheath jammed against the clamped core vibrates and the mean is wrong. Ruled out:
protected ends, reference-field damping (also off), correlated strength, contact forces on
the clamped particles (adding them made it worse; reverted).

`tensile.section_force` adds a second load cell (axial fiber tension across the mid-length
plane at the end of each frame, `res["section_force"]`). The shock cord "load at 100 %" now
uses it (5-frame mean):

| d | Marlow at 100 % | Section | Clamp |
| --- | --- | --- | --- |
| 6 mm | 27-40 N | 30 N | 2 N (spoiled) |
| 8 mm | 48-70 N | 43 N | 49 N |
| 10 mm | 80-120 N | 67 N | 77 N |

On 8 and 10 mm the section reads 13 % below the clamp (nylon: within 1-5 %). The section
misses the axial friction of contacts that straddle the plane, and the sheath share varies
between planes (8 mm at 100 %: 13 / 4 / 3 N at 0.3 / 0.5 / 0.7 of the length), so the true
load of the sheathed cord is uncertain by ~13 %. Not refitted for that reason.

### Load measurement: the solver is not converged at 1 iteration for stiff ropes

The section now sums the axial component of each crossing segment's full stretch-shear
force (`sim.axial`; `tension` dropped the shear part). Clamp vs mean of 5 sections
(0.3-0.7 of the length) at 30 / 50 / 80 % of the peak, and the peak, by solver iterations
per substep (25 cm, seed 0):

| | 1 iteration | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Steel: sections vs clamp | +7 / +4 / +5 % (planes differ 13 %) | +6 / +5 / +4 % | +6 / +5 / +1 % | 0 / +5 / -1 % |
| Steel: peak | 22.0 kN | 22.2 | 23.3 | 23.5 |
| Polyester: sections vs clamp | +10 / +8 / +7 % (planes differ 15 %) | +7 / +8 / +4 % | +3 / +3 / +1 % | +2 / +1 / +2 % |
| Polyester: peak | 7.72 kN | 8.57 | 9.01 | 8.56 |
| Nylon: sections vs clamp | 0 / +3 / +4 % | 0 / +1 / +1 % | -4 / +1 / +2 % | |
| Nylon: peak | 9.23 kN | 9.12 | 9.08 | |

With one iteration the axial force of the stiff ropes is not uniform along the rope (the
strain-read force differs between planes) and the break load is low: polyester ~10 %,
steel ~6 %. Nylon is converged at one iteration. From 4 iterations sections and clamp agree
within ~2 % (polyester) and the peaks settle (polyester 4 vs 8 within the seed scatter).
The fitted parameters of steel and polyester absorbed this error.

### Bends at 4 iterations; steel bend factor

Recalibration at 4 iterations, no parameter changed: steel 22.9 kN (seeds 23.3 / 22.6, min
22.5), polyester 9.35 kN (8.6 / 10.1, band 8.70-10.2). Both misses of the 1-iteration
calibration were the unconverged solver.

Bend efficiency, D/d 1 / 2 / 4 / 8, mean of 2 seeds:

| | Result | Target |
| --- | --- | --- |
| Polyester, factor 0.25 (unchanged) | 0.57 / 0.58 / 0.65 / 0.84 | 0.45-0.65 / 0.63-0.73 / ~0.77 / 0.83-0.85 |
| Steel, factor 0.02 (old fit) | 0.50 / 0.47 / 0.48 / 0.65 | 0.50 / 0.65 / 0.75 / 0.83 |
| Steel, factor 0.01 (chosen) | 0.69 / 0.68 / 0.61 / 0.76 | same |
| Steel, factor 0.005 | 0.71 / 0.73 / 0.63 / 0.78 | same |

Polyester: seed scatter is large (D/d 4: 0.73 vs 0.58), left at 0.25. Steel: no single
factor fits; the simulated curve is too flat (too strong at D/d 1, too weak at D/d 4) and
dips at D/d 4 for every factor. The 1-iteration fit only looked right because the
unconverged solver weakened the larger pins. 0.01 has the smallest overall error (rms ~0.13).

Diagnosis (seed 0):
- The D/d 4 dip is noise: factor 0.01 gives 0.67 / 0.72 / 0.68 at D/d 3 / 5 / 6, and
  without the bend term the sweep has no dip (0.72 / 0.75 / 0.72 / 0.83 at D/d 1/2/4/8).
  Without the term the strand already loses ~25 % at D/d <= 4 (load sharing and contact
  at the pin) and meets the target at D/d 4 and 8; the term should act only at D/d 1-2.
- The curvature the term uses is right: the solver's r*kappa on the pin (max 0.195 / 0.101
  at D/d 1 / 4) equals the wires' centerline curvature change (0.194 / 0.100) and scales
  with the pin (geometric r/R 0.168 / 0.068).
- A squared term, factor * (r*kappa)^2, was tried (0.06 / 0.12 / 0.25): 0.73/0.74/0.66/0.77,
  0.60/0.62/0.59/0.77, 0.37/0.45/0.51/0.75. Not better; dropped.
- The result is very noisy: the same settings (squared, 0.12, seed 0) gave 0.60 / 0.59 at
  D/d 1 / 4 on the 0.357 m specimen and 0.73 / 0.76 on a shorter one (the bend specimen's
  length followed the largest D/d of the run; now fixed to the D/d 8 length). With seed
  scatter of up to ~0.1 per point, two seeds cannot fit the curve's shape. Needs >= 5 seeds
  per point (a batch run), for steel and polyester alike.

### Bend sweep with 5 seeds (2026-12-14)

Current factors (steel 0.01, polyester 0.25, nylon 0.55), D/d 1 / 2 / 4 / 8, mean +- standard
deviation of 5 seeds (docs/bend.png):

| | Result | Target |
| --- | --- | --- |
| Nylon | 0.41+-0.04 / 0.62+-0.06 / 0.77+-0.06 / 0.91+-0.07 | 0.45-0.65 / 0.63-0.73 / ~0.77 / 0.83-0.85 |
| Polyester | 0.64+-0.04 / 0.60+-0.05 / 0.74+-0.06 / 0.90+-0.07 | same |
| Steel | 0.66+-0.04 / 0.64+-0.04 / 0.59+-0.04 / 0.75+-0.01 | 0.50 / 0.65 / 0.75 / 0.83 |

- Nylon and polyester: within about one standard deviation of the fibre-rope targets at
  every D/d (D/d 8 slightly high). Factors kept; validated.
- Steel: D/d 2 and 8 close, but too strong at D/d 1 (+0.16) and too weak at D/d 4 (-0.16),
  well beyond the scatter. The D/d 4 dip is real at this specimen (5 of 5 seeds below
  D/d 2). A possible physical cause, unverified: the wrap (pi (D + d) / 2) is ~0.34 lay
  lengths at D/d 2, ~0.56 at D/d 4 and ~1 at D/d 8; with less than a full lay on the pin
  some wires stay on the inside of the bend over the whole wrap and the load is shared
  unevenly. The target is a formula for multi-strand wire ropes; no 1x7 strand data at
  D/d < 10 was found. No single bend factor fits (0.005-0.02 tried); 0.01 kept as the
  smallest overall error. Known limitation.

### Cut tests at the QS speed (2026-12-14)

`scripts/cut.py`, 4 solver iterations for steel and polyester, protected ends, correlated
strength. Residual = peak with the cut / intact peak of the same seed. "Load" is the new
load-weighted fraction: the share of the mid-plane axial load that the uncut fibers carry
in the intact test at 80 % of its peak (fibers do not share load in proportion to area).

| Rope, cut | Seeds | Residual | Area | Load | Cut fiber back to 90 % |
| --- | --- | --- | --- | --- | --- |
| Steel 1x7 (0.3 m), 1 outer wire | 3 | 0.835+-0.015 | 0.857 | 0.857 | not within 15 cm |
| 2 adjacent outer wires | 3 | 0.702+-0.004 | 0.714 | 0.715 | not within 15 cm |
| 3 adjacent outer wires | 3 | 0.528+-0.004 | 0.571 | 0.572 | not within 15 cm |
| centre wire | 3 | 0.875+-0.016 | 0.857 | 0.851 | - |
| Polyester (0.6 m), 1 cover strand of 8 | 5 | 0.991+-0.024 | 0.922 | 0.978 | 7 cm (1 seed) |
| 2 cover strands | 5 | 0.977+-0.021 | 0.845 | 0.956 | 2 cm (1 seed) |
| 1 core yarn of 7 | 5 | 0.899+-0.058 | 0.946 | 0.875 | not within 30 cm |
| Nylon (0.6 m), 1 yarn of 21 | 3 | 1.025+-0.048 | 0.952 | 0.951 | 8-11 cm |
| 3 yarns of one strand | 3 | 0.731+-0.002 | 0.857 | 0.850 | 24-30 cm |
| 1 whole strand of 3 | 3 | 0.675+-0.023 | 0.667 | 0.666 | 27-29 cm |

- Steel: just below the net area, as it should be (1x7 with one outer wire cut <= 86 %).
- Nylon: a whole strand cut gives the net area; three yarns cut from one strand cost much
  more than their area (0.73 at 0.85), the eccentric-cut trend of the BSEE polyester
  elements. The earlier 0.54 for a cut strand (speed study) was before the nylon bend factor
  went 0.9 -> 0.55; not rechecked why. One yarn of 21 does not lower the strength: the cut
  yarn is back to 90 % within ~10 cm, so the cut section (20/21 of the yarns) is not the
  weakest place of a 0.6 m specimen whose strength scatters +-10 % between seeds; failure
  happens elsewhere. Physical for small damage; the 1.08 of seed 2 is above that and
  is run-to-run noise (below).
- Polyester: the residuals follow the load fraction, not the area. In the model the core
  (7 parallel filament yarns) carries ~80 % of the load and the 8 spun cover strands ~20 %,
  so cutting cover strands costs little. Consistent, but **the core/cover load split is not
  validated** (the 55/45 mass split is itself assumed); the BSEE target does not apply to a
  cover cut (all their elements carried load).
- **Recovery measurement fixed.** The first runs reported "back to 90 % within 2 mm" for the
  polyester and the single nylon yarn: the cut was located as the lowest-tension segment of
  the fiber, which found segments inside the clamps (also at zero tension), and the cut
  fiber was compared with the mean of all other fibers (core and cover together). Now the
  cut segment is found from its rest height and the fiber is compared with itself in the
  intact test at the same clamp force (`damage.recovery_profile`). Physics unchanged.
- **Section through a cut reads high.** Polyester, one core yarn cut, seed 0: sections at
  0.2 / 0.35 / 0.65 / 0.8 of the length agree with the clamp within 2 % at 50 / 80 / 95 %
  of the peak; those at 0.45 / 0.5 / 0.55 read up to 4 / 10 / 6 % high (intact: all within
  2 %). The clamp is right; the check in cut.py now uses the section at 0.25. Why the
  section through a cut reads high is not explained.
- **Runs are not bit-reproducible.** The same seed gave intact peaks 1-3 % apart between
  two runs (polyester 9235 / 9340 N; nylon 7986 / 7917 N); steel repeated exactly. Float
  atomics (Jacobi contact accumulation) sum in a different order each run and fracture
  amplifies it. Ratios of two runs therefore carry ~2-3 % noise; regression checks need a
  tolerance. Fixed-point (int64) accumulation of the contact corrections would make runs
  repeatable; not done.

### Regression set (2026-12-14)

`scripts/regress.py`: seven one-seed checks, ~12 min (straight breaks of the three ropes and
nylon elongation, shock cord load at 100 %, steel with one wire cut, steel and nylon at
D/d 2). Tolerances just above the run-to-run noise. Run before accepting a physics change;
`ml/regress_baseline.json` holds the reference values.

### Shock cord past sheath lock (2026-12-14)

8 mm, 0.25 m, clamp vs the section load at five planes (0.2 ... 0.8 of the length):

| | 1 iteration | 4 iterations | 16 iterations |
| --- | --- | --- | --- |
| Section spread at 40 % / 100 % / 110 % strain | 30 / 48 / 89 % | 10 / 22 / 56 % | 17 / 12 / 11 % |
| Mean of the sections at 100 % | 56 N | 53 N | 50 N |
| Clamp at 100 % | 49 N | 40 N | 37 N |

- Smaller time steps (dt / 4, 16x less mass scaling) changed nothing: the spread is a
  fixed pattern, not inertia. It is convergence: the stiff fine sheath on the soft core
  is far from converged at 1 iteration where strands cross, and single sections sample
  that. The earlier "not convergence" (open item) was read at the peak and was wrong.
- At 16 iterations the sections agree and the clamp reads ~25 % low past lock: load
  reaches the clamped part through sheath contacts, which the clamp reading (segments
  entering the clamp) does not see. The 6 mm clamp spoiling (above) is the same at 1
  iteration; at 4 iterations the 6 mm clamp reads sensibly (31 N vs 34 N).
- Change: the shock cord runs at 4 iterations (`STIFF_ITERATIONS`) and its load is read
  from the mean of five sections (`section_force_avg`); the mean at 4 iterations is within
  ~4 % of 16 iterations up to 100 %. Load at 100 %: 6 / 8 / 10 mm 34 / 54 / 84 N, all
  inside the Marlow bands (27-40 / 48-70 / 80-120 N; before: 30 / 43 / 67).
  Regression check: all other ropes unchanged.
- **Break is not converged.** 8 mm peak (mean of sections) and strain at break:
  1 iteration 2.7 kN at 2.31, 4 iterations 1.0 kN at 1.97 (clamp 1.3 kN), 8 iterations
  0.54 kN at 1.82 (sheath breaks, the rubber core does not by 2.5). Better convergence
  lets the strain concentrate in the locked sheath where strands cross, which breaks
  earlier. A converged value needs 16+ iterations (8 already take 98 min for one pull).
- Break targets: Robline's polyester shock cord table (25 / 45 / 81 g/m, close to
  Marlow's) gives 66 / 111 / 166 daN for 6 / 8 / 10 mm; Southern Ropes' coarse classes
  (300 / 500 / 500 kg) are 3-4x higher. At 4 iterations the clamp peaks were 0.80 / 1.23 /
  1.91 kN, 10-20 % above Robline, without tuning.

### Float32 positions (2026-12-15): the shock cord was drifting, not unconverged

The cyclic test at 4 iterations blew up while unloading (at ~30 % strain 523 J of friction
in 20 frames, for ~3.6 J of loading work; 415 segments broken). The sheath had crept along
the core and bunched at the upper clamp until it jammed.

- **Cause: rounding of float32 positions.** The scaled mass makes the displacement of a
  force per substep tiny (~1e-8 m for 1 N on a sheath particle), the spacing of float32 at
  z ~ 0.1 m. Small forces are lost, more so at larger z. The same pull at other z offsets,
  mean sheath slip at mid length at 85 % strain: normal 8.2 mm, centred on z = 0 0.6 mm,
  moved by +1 m the whole cord drifts by 8-24 mm.
- Not the cause: contact averaging (momentum-conserving version drifts too), absolute
  damping, friction (only tested to 28 %). A smaller dt does not help, since mass scaling
  keeps F dt^2 / m constant; that is why dt / 4 changed nothing in the section above.
- **Fix: positions (and clamp displacement) in float64**, differences taken in float64, the
  rest float32. At 99 % strain: sheath slip 14.5 -> 0.000 mm, five sections 44.2-48.9 N ->
  44.7-45.1 N. No material parameter changed. Cost: ~1.8x run time on the shock cord.
- Two cycles to 100 %, back to 1.6 N: no broken fibers, clamp within ~2 % of the sections
  (it no longer needs the five-section mean), both cycles repeat (top 45.3 N, bottom strain
  0.139). Loss 20 / 16 % from the internal dissipation, 29 / 21 % from the loop area
  (target ~15 %, plausible 10-27 %). The ~5 % gap in the closed second loop is not
  explained; the solver's velocity damping is not counted in the internal sum.
- Two patches tried first, an axial sheath grip and a limit on the contact separation
  speed, treated the symptom and were dropped.
- **Other ropes (2026-12-16): no parameter changed.** Paired runs (same seeds 0 / 1 / 2)
  of the float32 code, float64, and float64 without absolute damping:

  | | float32 | float64 | float64, no abs. damping |
  | --- | --- | --- | --- |
  | Polyester break kN | 8.39 / 10.09 / 9.23 | 8.31 / 9.65 / 9.10 | 8.26 / 9.83 / 9.24 |
  | Nylon D/d 2 efficiency | 0.61 / 0.65 / 0.66 | 0.52 / 0.63 / 0.64 | 0.51 / 0.64 / 0.65 |

  A first one-seed check had flagged both (polyester -9 %, nylon bend -0.12). The polyester
  flag was noise of the float32 code: seed 0 gave 9.13 kN one day and 8.39 kN the next. The
  nylon bend mean is 0.60-0.61, the value the bend factor was fitted at (0.61), a little
  under the 0.63-0.73 target. With float64 the polyester repeats to the last digit shown
  (8.304 / 9.652 / 9.100 twice); the nylon bend still varies by up to 0.035 between repeats.
- **Regression set:** three-seed means for polyester, nylon and nylon bend; pulls stop after
  the break. New baseline: steel 23.11 kN, polyester 9.02 kN, nylon 8.91 kN (18.3 % at 50 %
  load), steel cut 0.837, bends at D/d 2 steel 0.621 / nylon 0.612, shock cord 45.3 N at
  100 %. ~29 min, 16 of them the shock cord.
- **Contact search fixed (speed only).** The search radius used the longest segment, broken
  ones included, whose "length" is the gap between the fiber ends: frames got up to 9x
  slower after the first break. A nylon pull takes 5 min instead of 37.
- **Void since float64:** everything in "Shock cord past sheath lock" above (spread, clamp
  deficit, iteration counts, break loads). Redone below.

### Shock cord closed with a known gap (2026-12-16)

One refit with float64 positions, then no more: rubber E 2.25 -> 2.7 MPa (load at 100 % had
dropped to 45 N) and sheath E 7.0 -> 4.1 GPa (textile polyester, assumed, picked for the 8 mm
break). Pulls at 4 iterations, one seed each; sections = mean of five planes:

| | Load at 100 % N (Marlow) | Break, sections kN | Break, clamp kN | Robline kN |
| --- | --- | --- | --- | --- |
| 6 mm | 37 (27-40) | 0.64 | 1.33 | 0.66 |
| 8 mm | 52 (48-70) | 1.44 | 1.99 | 1.11 |
| 10 mm | 84 (80-120) | 2.20 | 3.25 | 1.66 |

Three cycles of 8 mm to 100 % and back to 1.6 N: no broken fibers, cycles 2 and 3 identical,
loss 21 / 17 / 17 % from the internal dissipation, 30 / 22 / 22 % from the loop area
(target ~15 %, plausible 10-27 %).

- **Usable:** load-extension up to ~170 % strain and the cycle loss. Size scaling at 100 %
  holds for 6 and 10 mm, which were not fitted.
- **Not validated: the break load.** 8 and 10 mm are 30-33 % above Robline on the sections and
  80-100 % above on the clamp. 6 mm matches on the sections but is twice Robline on the clamp,
  so that match proves nothing.
- **Unexplained: clamp against sections after lock.** Within ~6 % up to ~170 % strain, then
  the sections read 0.44-0.48 (6 mm) and 0.63-0.72 (8 and 10 mm) of the clamp, steadily and
  before any fiber breaks, so it is not noise or rupture. A static rope carries the same load
  everywhere. Candidates, none tested: load crossing the plane through contacts, which the
  section sum does not count; contact and stretch constraints not converged at 4 iterations;
  damping drag.
- Convergence of the break with iterations was not checked with float64.
- For the dataset: use the shock cord up to ~170 % strain; leave out lock-up and break until
  the two load readings agree.

### Shock cord past sheath lock, iterations with float64 (2026-12-21)

`scripts/shockcord_converge.py`: 8 mm, 0.25 m, one 4-iteration pull to 120 %, then 4 / 8 / 16 / 32
iterations from that state. Loads are means over a ±1.2 % strain window, clamp / five sections, N.
The 32-iteration pull was stopped at 185 % (nothing broken yet): its break would most likely be at
the termination too, see below. Its checkpoint is kept.

| Iterations | 160 % | 170 % | 175 % | 180 % | 182 % | First break at | First breaks, mm from the protected end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 79 / 77 | 94 / 89 | 148 / 144 | 313 / 235 | 414 / 277 | 215 % | 34-72 (free length) |
| 8 | 78 / 77 | 94 / 88 | 148 / 145 | 314 / 248 | 416 / 299 | 187 % | 0-2 |
| 16 | 78 / 76 | 96 / 88 | 147 / 147 | 289 / 272 | 411 / 321 | 185 % | 1-2 |
| 32 | 78 / 76 | 97 / 88 | 149 / 147 | 308 / 266 | 375 / 325 | none by 185 % | - |

- **Converged at 4 iterations up to 175 %**: all four runs within ~3 %. The usable range is 175 %,
  not 140 %.
- **Past 175 % the clamp-section gap is (at least partly) convergence.** At 182 % the sections read
  33 / 28 / 22 / 13 % under the clamp at 4 / 8 / 16 / 32 iterations. A static rope carries one load.
- **The break is not measured.** At 8 and 16 iterations the first 12 fibers all break within
  ~4 mm of the edge of the protected ends (`grip_len` 3 cm): the test's termination fails, not the
  cord. That the two agree (185-187 %, clamp peaks 1.03 / 1.00 kN, near Robline's 1.11) says
  nothing about the free length. The clamp peaks are also single-frame spikes: the sections peak
  at 0.45 / 0.53 kN. At 4 iterations it breaks in the free length, but there the lock-up is not
  converged.
- To measure it: a longer specimen with longer protected ends, so that the strain raised by the
  clamp has died out where fibers may break. Not run yet.

### Several bars: same-direction and reverse bends (2026-12-16)

`rope_sim/pins.py`, `scripts/multibar.py`: any number of fixed pins along a planar path of
arcs and straight gaps; the rope is laid on, then both clamps pull outward (strength) or only
one (capstan). bend.py is unchanged and serves as the check.

**Checks**
- One pin, 180 deg, steel, seed 0: 15.97 kN per leg against 16.16 kN from bend.py (bent the
  other way 14.46). Load-travel curves, pin force and wire tensions agree up to the first break.
- **How the rope is laid on matters for the steel peak.** Bending the whole arc at once instead
  of laying it on from the middle gave 12.9-13.0 kN against 15.1-16.2 kN (3 seeds, both
  directions). The load when the first wire breaks differed by only a few percent; what changed
  is whether the other wires pick the load up again.
- Capstan T1/T0, mu 0.2, one 90 deg pin (theory 1.37): plain fiber 1.33 at 4 iterations, 1.18
  at 1; its S path 1.90 (theory 1.87). Nylon rope 1.36-1.42 at 1 iteration. Steel 1.25 / 1.25 /
  1.30 at 4 / 8 / 16 iterations, 5-9 % low; over two pins 1.48 (U) and 1.6 (S) against 1.87 at
  4 iterations. The steel deficit is only partly convergence, the rest is unexplained.
- `pin_force` is not a usable load: a plain fiber reads ~40 % high at 4 iterations and ~30 %
  low at 1. Nothing uses it for strength.

**Strength**, D/d 2, 90 deg per pin, mu 0.2, peak of the mean leg load / straight break of the
same length and seed, mean (std). Spacing = between arc middles, in lay lengths.

| Steel 1x7 | one pin | U (same direction) | S (reverse) |
| --- | --- | --- | --- |
| spacing 0.42, 3 seeds | 0.73 (0.03) | 0.80 (0.02) | 0.68 (0.02) |
| spacing 0.75, 2 seeds | 0.71 (0.02) | 0.75 (0.02) | 0.60 (0.01) |
| spacing 1.17, 3 seeds | 0.73 (0.03) | 0.66 (0.01) | 0.80 (0.01) |
| spacing 1.50, 2 seeds | 0.71 (0.02) | 0.81 (0.01) | 0.72 (0.02) |

| Gap between arcs | one pin | U | S |
| --- | --- | --- | --- |
| Nylon 0.25 lay, 3 seeds | 0.62 (0.08) | 0.60 (0.05) | 0.68 (0.06) |
| Nylon 1 lay | same | 0.59 (0.06) | 0.61 (0.04) |
| Polyester 0.25 lay, 3 seeds | 0.73 (0.04) | 0.56 (0.01) | 0.67 (0.01) |
| Polyester 1 lay | same | 0.60 (0.01) | 0.73 (0.05) |

- **Steel: which of U and S is weaker depends on the spacing**, by 10-15 points. Idea tested:
  a whole lay apart, the same wires are on the inside of both U bends; half a lay apart, of
  both S bends. It predicted spacing 1.50 (U strong, S weak: yes) but also U = S at 0.75 (no:
  0.75 against 0.60). So wire position matters, but that rule alone does not describe it.
- **Polyester: U is 11-13 points weaker than S** at both spacings, in every seed; S at 1 lay
  equals one pin. Possible reason, untested: in a U the length difference between inner and
  outer yarns adds up over both bends, in an S it cancels. The clamps, ~2 lay lengths away, stop
  yarns from evening it out, so a longer rope may show less.
- **Nylon:** S at the close spacing is 5-10 points stronger than U in each seed; at 1 lay
  there is no difference beyond the scatter.
- In the fiber ropes single yarns break from 4 % of the break load on, so the first break says
  nothing about strength there; it is only useful for steel.
- **No measured data** for any of these ropes over two pins was found: these are predictions.
- **For the dataset:** spacing (in lay lengths) and bend direction must both be varied. A
  model that sees only the local curvature cannot reproduce the steel result.

Regression after the solver change (pin contact moved into a method): steel straight, steel and
nylon bends unchanged.

### Rate and creep as rope-level terms (2026-12-16)

Decided for the rate, same reasoning for creep: no fiber-level simulation, a
closed-form factor per rope family on top of the learned law (`ml/rope_sim/time_effects.py`).
The effects are small, the fiber simulator could only return the coefficient put into it, and
the mass-scaled solver cannot do real dynamics anyway. Shock loads come mostly from the masses,
which the real-time solver has.

- **Rate:** only nylon, +7 % stiffness per decade of strain rate above 1e-3 /s, capped at +24 %.
  Measured: +24 % from 100 s to 3 s periods at 0.4-1.5 % of the break load, almost nothing at
  2.5-13 %, none when wet (literature.md). A choice between those; snatch rates (1-10 /s) are
  far outside what was measured. No effect on the break load: no data. To be checked with the
  80 kg drop test (9.2 kN at 0.16 s) once the real-time solver exists.
- **Creep:** strain grows with log10(time), proportional to the load. Nylon 0.6 % x load
  fraction per decade, from slopes measured on wet PA6 sub-ropes. Against the total creep of the
  same tests, with the 1 s start time chosen beforehand: 1.13 / 1.84 / 2.04 % against measured
  1.10 / 1.80 / 2.10 % after 424 / 838 / 405 days at 25 / 39 / 45 % load; after 3 h 0.61 / 0.94 /
  1.09 % against 0.60 / 0.80 / 0.70 % (up to 0.4 points high).
- Polyester 0.10 % per decade (load not stated, 30 % assumed); rubber 1.5 % of the deflection per
  decade (gum natural rubber, not measured on shock cord); steel none.
- In a scene of a few minutes: nylon +0.45 %, polyester +0.25 % at 30 % load, hardly visible;
  shock cord at 100 % stretch +3.7 points.
- **Not covered:** recovery after unloading (about two thirds of the nylon strain came back in
  the tests), creep rupture (nylon at 50 % load can fail within a day), wet against dry.

### Training data: recorder and trial set (2026-12-16)

`rope_sim/record.py` (what is stored), `rope_sim/protocol.py` (load programs),
`scripts/dataset.py` (case list, generation, checks, report). Six scenarios per rope: straight
with load cycles, cut fibers, one pin, sliding over a pin, two pins, free bending.

Checks (`dataset.py check`):

| | Result |
| --- | --- |
| Loose steel rods bent in an S, M / kappa against 3 EI | 1.013 |
| Straight pull against `run_tensile` | steel 22.94 / 23.14 kN, nylon 8.68 / 8.56 kN |
| One pin, 180 deg, D/d 2, steel, against `run_pins` | 14.43 / 14.54 kN |
| Work at the ends against work in the slabs, largest gap | nylon axial cycle 0.1 %, steel free bend 2.8 %, polyester free bend 9 %, nylon free bend 52 % (below) |

- **`pins.py` bug fixed:** on a path with two arcs the clamps jumped by millimetres while nothing
  was wrapped yet. The two-pin results above start wrapped and do not change (steel U 0.25 lay
  18.18 against 18.01 kN, S 1 lay 17.83 against 17.86 kN).
- **Known limit, bending moment while fibers slide.** In free bending the recorded nylon moment
  misses the moment balance by up to 17 %. The error is proportional to the fiber friction
  (zero without it) and vanishes when the bend is held: friction between fibers across the
  plane is not counted. Learn the bending moment from settled records (stage `hold`).
- **Cut and broken fibers are left out of the section fit.** A cut fiber slides back from its gap;
  with it in the fit the slab at the cut read 490 % strain in a shock cord stretched to 165 %.
- **The shock cord is recorded up to 140 % strain only.** Past ~150 % the sheath locks from the
  ends inwards and the force is no longer the same along the rope: its range between the
  protected ends is 0.8 / 1.1 / 3.5 / 13 % of the peak at 140 / 150 / 160 / 165 % (with cuts 1.8 /
  5.4 / 24 % at 140 / 150 / 160 %). Such a rope is not in equilibrium, so the earlier limit of
  ~170 % was too generous, and the clamp against section gap (open item 1) is at least partly this.
- The same measure for the other ropes just before the first break: nylon 2-3 %, steel 2-3 %,
  polyester 5-8 %. `report` prints it.
- The polyester peaks of the trial set (10.45 and 9.07 kN) differ by seed, like the three-seed
  scatter above.
- Cut cases rerun with both changes, largest slab strain just before the first break (rope
  median in brackets): steel 11.5 -> 1.45 % (1.42), nylon 28 -> 25 % (24), polyester 25 -> 15 % (13),
  shock cord at 139 % 297 -> 148 % (142). Peaks unchanged within 0.7 %.
- **Cost, mean per case:** nylon 62 s, polyester 95 s, steel 61 s, shock cord 673 s (at the old
  165 % limit). 100 cases each of the first three take ~6 h or more (later cases have more load
  cycles than the trial's), 20 of the shock cord ~4 h. Under 2 GB.

### Dataset generated, first material model (2026-12-17)

**Data.** Nylon and steel: 100 cases each (blocks of 20 in the scenario shares), 273 / 199 MB,
mean 95 s per case when run alone. No bad values, no case hit the record limit. Peaks: straight
nylon 0.83-1.01, steel 0.97-1.01 of the reference break load. Two jobs sharing the GPU each ran
~2x slower: no gain from running cases in parallel. Shock cord (20) and polyester (100) follow.
- Nylon free bending gives few rows (3.8 k): the specimen is short and most of it is in the
  protected ends. Bending is learned mostly from the pin cases.
- Cut cases: the force along the rope varies by up to 10-13 % of the peak (fiber-fiber contact
  across the plane is not counted near a cut; see "Section through a cut reads high").

**Features** (`scripts/features.py`): one row per record and slab. Three findings changed them:
- A cut or broken steel wire is slack for centimetres from its break, so the slab's own
  broken fraction did not explain the tension. Added `near2/8/32`: broken area weighted by
  exp(-distance to the fiber's nearest break / 2, 8, 32 d).
- On pins a laid rope turns: the measured twist changes the steel tension a lot. Twist is now
  the third strain of the energy and the torque a target (was a reserved zero slot).
- A wire changes side every half lay and on a pin the wire tensions even out over about a lay
  (steel lay 14 d). Added the strains averaged over one lay (`eps_lay`, `kd_lay`, `twd_lay`).

**Model** (`scripts/train.py`): energy g(strain, curvature, twist | context) with tension,
moment and torque as its derivatives, Hessian penalty for a stable solver, plus a head for the
fiber utilisation; 3 x 64 SiLU, 6000 steps on the CPU (2 min). Held-out cases (index % 10 == 9),
rms error of the tension in % of the break load:

| | ax | cut | free | pin | slide | two |
| --- | --- | --- | --- | --- | --- | --- |
| Nylon, first version (slab inputs only) | 2.9 | 3.6 | 0.9 | 3.1 | 3.2 | 3.6 |
| Nylon, with twist, nearby breaks, lay averages | 2.0 | 1.7 | 0.2 | 2.2 | 1.6 | 2.9 |
| Steel, first version | 5.5 | 7.8 | 4.1 | 7.6 | 14.5 | 11.2 |
| Steel, with twist, nearby breaks, lay averages | 1.7 | 2.1 | 2.1 | 5.6 | 14.0 | 7.6 |

- **Gap: steel over pins.** On the pin the error is 7-14 % in training and in test; one held-out
  slide case (D/d 5.2, pin friction 0.27, load cycles) is 24 % too high. That case is
  physical: wires yield bending over the pin and come off it with a permanent set, so its legs
  carry 0.57 of the break load at 0.9 % strain where a straight strand carries 0.92. Only the
  15 slide cases show this. Closed below ("Steel strain on pins").
- Moments: nylon bending moment 8-15 % of its scale (trusted in held bends only), steel 1-6 %.

**Steel strain on pins (2026-12-17).** The steel pin error was as large in training (5-9 %) as
in test, so the inputs, not the network, were short. Rows of other cases with nearly the same
inputs differed by 4.5-6 % in tension, rows of the same case by 1 %. The cause:
- On pins with D/d < 8 the 1x7 strand flattens: the outer ring opens on the far side, the core
  wire reaches the pin (in >= 10 % of the contact rows; at D/d >= 8 it stays 1.5 wire diameters
  off, as for a round strand) and the wires lie side by side, 6.9 mm wide for a 5 mm strand.
  The section centre sinks up to 1.2 mm (median 0.1 d) and its strain drops by up to
  0.8 of the reference strain while the wires keep their load (e.g. centre strain -0.0003 at
  0.49 of the break load, legs +0.0049 at 0.59).
- The mean wire strain follows the tension through the bend, but not in straight legs: a wire
  that slipped over the pin stays slack along the whole leg (strains 0.0005-0.008 in one
  section), and N / strain then scatters 1.74-2.71 between cases, against 2.03-2.06 for the
  centre strain.
- So the steel strain input (`features.py`, `WIRE_STRAIN`, `WIRE_KD`) goes from the centre
  strain at kd <= 0.01 to 1.115 x the mean wire strain at kd >= 0.04 (factor fit on straight
  slabs, rms 5e-4). Fiber ropes keep the centre strain (working strain 10-100 x the effect).
- Whether a real 1x7 strand lets its core through to a pin is doubtful; if not, the reference
  sim over-flattens strands at D/d < 8 (open item 8).

The network is now 3 x 256 (CPU, ~12 min). Held-out tension error, % of the break load:

| | ax | cut | free | pin | slide | two |
| --- | --- | --- | --- | --- | --- | --- |
| Nylon, 3 x 256 | 1.3 | 1.5 | 0.3 | 1.5 | 1.2 | 2.7 |
| Steel, centre strain, 3 x 64 | 1.7 | 2.1 | 2.1 | 5.6 | 14.0 | 7.6 |
| Steel, centre strain, 3 x 256 (steel alone) | 1.3 | 1.4 | 1.8 | 4.9 | 12.7 | 6.7 |
| Steel, wire strain, 3 x 256 | 1.5 | 2.2 | 0.8 | 2.8 | 7.0 | 4.1 |
| Steel, blended strain, 3 x 256 | 1.4 | 1.6 | 1.0 | 3.1 | 10.9 | 4.1 |
| Steel, wire strain, 3 x 256, held-out fold 8 | 1.1 | 5.7 | 0.4 | 4.6 | 6.2 | 3.5 |
| Steel, blended strain, 3 x 256, held-out fold 8 | 1.2 | 5.1 | 0.8 | 2.9 | 3.4 | 3.3 |

- The held-out slide column is one case (two in fold 8), so it is noisy; over both folds the
  blend is better on pins (3.0 against 3.7) and the wire strain on slides (6.6 against 7.1).
  The blend is kept: it is also the one that is consistent in straight legs.
- Where the rest is (all rows, blended, 3 x 64): intact legs 1.9-2.9 %, as straight pulls;
  legs near broken wires 5.5-7.9 %, legs with plastic set 6-7 %, on the pin 6-7 %. What is
  left is post-break and post-yield history, not the strain measure.

**All four ropes: one network per rope, polyester load weights (2026-12-18).** With polyester
(100 cases) and shock cord (20) added, one network for all four ropes fitted each of them
worse than before: nylon on pin 1.5 -> 1.8 %, two pins 2.7 -> 3.7 %, also in training (pin
1.56 -> 2.07 %). Giving every rope the same share of each batch as before (2048 rows per rope)
changed nothing, while nylon alone came back to pin 1.35 % and its moment from 12 % to 3 %. So
`train.py` fits one network per rope (TR_OUT/<rope>/model.pt); the solver evaluates one rope at
a time anyway.

Polyester cut cases were the next gap (cut 6.3 % in training, 7.3 % held out; kNN gap between
cases 9 %, within a case 1 %). The model core is nearly straight and the sheath a 30 mm helix,
so the core carries 0.76-0.78 of the tension on 0.38 of the area (fiber forces E x area x
strain at 40 % of the break load; utilisation x area gives 0.75-0.82). The damage columns
weighted fibers by area, so a cut sheath (cut 6: 31 % of the area, 10.4 kN) and a cut core
(cut 10: 37 %, 4.7 kN) looked alike. `features.py` now weights cut, brk, near* and set by the
load share (`CORE_LOAD_SHARE`, polyester only: for nylon and steel the shares equal the area
shares within 1 %; the shock cord sheath is slack until lockout, so its share depends on the
strain). Polyester cut: 6.3 -> 3.1 % in training, 7.3 -> 4.2 % held out, slide 7.8 -> 5.5 %.

Shock cord: tension 0.1-0.5 % alone (0.6-1.3 % joint). Its moment is poorly held out (65 % of
its scale on one test case, ~37 held-bend rows; 3 x 64 is no better and loses tension), but
the scale is tiny (about 0.006 N m). Kept at 3 x 256.

Held-out tension error, % of the break load (fold 9, one network per rope, 3 x 256, ~8 min each):

| | ax | cut | free | pin | slide | two |
| --- | --- | --- | --- | --- | --- | --- |
| Nylon | 1.3 | 1.4 | 0.2 | 1.5 | 1.1 | 2.3 |
| Polyester | 1.5 | 3.8 | 0.2 | 4.1 | 5.2 | 5.5 |
| Steel | 1.5 | 1.6 | 0.6 | 2.8 | 9.8 | 3.9 |
| Shock cord | - | - | - | 0.1 | - | 0.3 |

- Moments: nylon 2-5 % (12-16 % in the joint network), steel 0.5-7 %, polyester 2-12 %.
- Run to run (seed, sampling) the errors move by about 0.15.
- Polyester on pins (4-6 %) is open item 10: in the straight legs of pin cases the strain at a
  given tension is 1.3-1.6 x that of a straight pull at 0.1-0.2 of the break load (after the
  bend the braid has settled), 1.03-1.1 x at 0.3-0.6.

### Learned model in the demo chain; rate, creep and a drop test (2026-12-18)

`ml/scripts/export_model.py` writes the four networks to `public/model/` (float32, 4.4 MB) with
the scales, a set table (median set against eps_max, made monotone) and the 99.9th percentile
of the trained strain. `src/material/ropeNet.ts` evaluates them in JS (energy, gradient by
backprop, utilisation); `tools/check_model.ts` matches PyTorch to 1e-5 (energy), 1e-6
(gradient). The demo chain (`demo/rope/learned.ts`) feeds strain, maximum, reversal strain,
direction and the set; bending, twist, contact and damage inputs are zero there. One network
call is ~0.2 ms in JS, so the law is tabulated: first loading per quantized reversal strain,
unloading per quantized history, both shared by all segments (per-segment unloading tables
rebuilt 3800 times in 20 s of a swinging weight). All four ropes at 60 fps with 225 kg hanging.

Rate and creep (`src/material/timeEffects.ts`, same constants and formulas as
`rope_sim/time_effects.py`) act in `demo/rope/chain.ts`:

- Creep shifts the strain the law sees, stepped in the strain-hardening form. Nylon at 26 % of
  the break load for 300 s: 0.370 %, the closed form gives 0.37 %.
- The rate factor multiplies the law. Its strain rate is the mean over the current cycle
  (strain gained in the last loading leg over the time since that leg began). The
  instantaneous rate falls to zero at every turning point, so the effect vanished at the peak
  and became a loading-only damper (peak +1 %, first-catch loss 57 -> 66 %). Holding the last
  loading factor through unloading left a rope that settles on an unloading leg 24 % stiffer
  for ever. The cycle mean is continuous at the turn and decays at rest (1.24 -> 1.13 within
  60 s of a dying oscillation). The leg starts at the time of the extreme, not at its detection
  a reversal tolerance later (from the detection time every leg began at the cap).

Drop test, `tools/drop_test.ts`: a mass falls and a 2.6 m rope catches it (81 nodes, 7
substeps at 600 Hz). The climbing-rope standard drop (80 kg, 4.6 m on 2.6 m, 9.2 kN for a
10.3 mm dynamic rope) breaks our 6 mm laid nylon (8.9 kN), so it checks the dynamics, not a
measured peak. The quasi-static balance is the model's own first-loading curve:

| | peak kN | at ms | stretch % | balance kN | first-catch loss % |
| --- | --- | --- | --- | --- | --- |
| Nylon, 1.3 m fall, no rate/creep | 5.70 | 167 | 23.4 | 5.93 | 57 |
| Nylon, 1.3 m fall | 5.97 | 153 | 21.3 | 5.93 | 58 |
| Nylon, 4.6 m fall | 12.29 | 127 | 32.6 | 11.38 | 55 |
| Polyester, 1.3 m fall | 9.13 | 88 | 11.8 | 9.27 | 10 |
| Nylon, classic law, 1.3 m fall | 5.94 | 163 | 23.1 | 6.12 | 50 |

- Without rate effects the peak is 4 % under the balance (the energy taken by hysteresis on
  the way up); the rate factor (strain rates 25-35 /s, factor at the 1.24 cap) puts it 1-8 %
  above. Doubling the node masses (mass scaling on/off) changes nothing.
- Peak at 130-170 ms and more than half of the energy lost in the first catch, as for
  dynamic ropes (9.2 kN at ~160 ms; near-critical damping after the peak).
- Polyester loses only 10 %: open item 12.

### The chain on the GPU (2026-12-18)

`src/gpu/ropeNetGPU.ts` evaluates the networks in WGSL: one 256-thread workgroup per 16 inputs
(weights read once per 16), pre-activations in registers, hidden weights stored twice
(transposed for the forward pass, as exported for the backward pass). Against the float64 CPU
evaluator (exported test rows plus 2000 random inputs per rope): g within 1e-4, dg/dx within
1.5e-5 of up to 4. 0.3-0.5 us per evaluation (a JS call is ~195 us).

`src/gpu/chainGPU.ts` is `demo/rope/chain.ts` step for step, one workgroup per rope: the
Thomas solve becomes parallel cyclic reduction, and the event-driven tables are per segment.
The step kernel requests a table when its history key changes; an indirect network dispatch
and a gather pass fill it before the next substep, so each substep uses the tables of the
current history, as on the CPU. Two float32 traps:

- `x += v h` lost gravity: a node moves g h^2 ~ 5e-8 m per substep, below the spacing of a
  float32 position of a few metres. Substep start positions and displacements are now separate
  (velocity = displacement / h, segment vectors from the two parts).
- An unloading table requested half a band before it is needed can still be one substep late
  in a fast drop; extrapolating the old table created energy (polyester rebounded 3.7 m from a
  1.3 m fall). Now no extrapolation, and a straight line to the set for that substep.

Drop tests, CPU / GPU (80 kg on 2.6 m): nylon 1.3 m fall 5.974 / 5.975 kN at 153 ms, rebound
0.776 / 0.776 m; polyester 9.131 / 9.131 kN; steel 5 cm 11.54 / 11.77 kN, same timing and
rebound. One 1/60 s frame (24 substeps, 81 nodes): 1 rope 2.2 ms, 64 ropes 11 ms, 1024 ropes
102 ms; the CPU chain 2.5 ms per rope. The demo runs learned materials on the GPU
(`demo/rope/gpuChain.ts`, own device, state read back asynchronously for drawing), 60 fps.

The held point now follows the mouse at most at 8 m/s (both chains): a pointer jump of half a
metre in one frame was a 30 m/s yank and broke a rope carrying 225 kg (92 kN on the CPU too).

### Why a touch broke the rope; hand, secant and branch fixes (2026-12-18)

"The rope breaks as soon as the mouse touches it" had three causes (`tools/hand_test.ts`,
`tools/osc_test.ts`, `tools/loop_probe.ts`):

1. **The hand was infinitely strong.** The held node was kinematic: it went where the pointer
   went, whatever the force. With 225 kg hanging, a 5 cm move pulled 6-12 kN, a 0.5 m drag
   6-18 kN, and every rope but the shock cord broke in some move (steel from a 5 cm jump). The
   hand is now a stiff spring (4 kN/m) with a force cap (0.6 kN, about what a person pulls),
   folded into the held node's implicit step (mass m + k h^2, prediction moved towards the
   hand), so the direct chain solve sees it; past the cap the rope slides through the hand.
   The grab keeps the offset between the pointer and the node (the hand used to jump up to
   24 px, ~10 cm, onto the pointer). Now no move breaks any rope at 225 kg; steel stays below
   16 % of its strength (CPU and GPU, `gpu-check.html`).
2. **A lagged secant stiffness created energy.** The learned law's secant came from the end of
   the previous substep. On a stiffening curve (steel) that pulls too little while a segment
   stretches and too much while it shortens. The secant is now taken at the current strain in
   every iteration (a table lookup), as for the classic laws.
3. **The learned hysteresis loops ran the wrong way round.** The network's branch levels are off
   by a few % of the force: steel unloads from 8 % above its loading curve (11.3 against
   10.4 kN at 0.35 %), above its reloading curve too, so every oscillation gained energy. A
   1000 kg block on steel, left alone, grew from rest to 2.4..18 kN in 5 s (the classic steel
   settled in 1 s). Polyester (at 3 %) and the shock cord did the same at small amplitudes.
   The chain now anchors each unloading / reloading table where it starts: an unloading branch
   may not start above the force at the reversal, a reloading branch not below it (only the
   energy-creating direction is corrected: a drop on unloading, which the network learned for
   nylon, dissipates and stays), and reloading meets the first-loading curve at em - band. The
   learned shapes stay. Loop work over a cycle, before / after: steel 0.35 % +-0.1: -9 % / +0.8 %;
   polyester 3 %: -4.6 % / +0.6 %; nylon 25 %: +3.2 % / +3.4 %; polyester 9 %: +2.7 % / +2.6 %.
   1000 and 2000 kg on steel now settle (9.81 kN); drop tests unchanged (nylon 5.97 kN, 58 %
   loss; polyester 9.13 kN). Open item 13 for the model itself.

Left as physical: with a light weight on steel (25 kg) the hand can throw the weight up ~0.45 m;
caught by the stiff rope it gives a one-substep peak of 22-27 kN (energy balance 15-19 kN), no
break (a break needs ~3 substeps over the strength). Steel really is that harsh with slack.
The steel drop check's peak is a second catch after a bounce and moves with small changes
(CPU / GPU now 13.3 / 11.6 kN; quasi-static energy balance 10.7 kN).

### Breaks over a bar (2026-12-18)

The chain now breaks a rope bent over a bar earlier, as much as the fibre-level pin tests say.

**The learned utilisation network as the break criterion, tried first.** `tools/util_probe.ts`
feeds it what the chain would give for a uniform 180 deg wrap round a pin (curvature x d =
2 / (D/d + 1), its lay average, pin curvature d/D, contact load = tension x curvature, history
of a first loading) and looks for the tension where the largest fibre utilisation reaches a
threshold.
- With the straight break's utilisation as the threshold (nylon 0.47, polyester 0.76, steel
  0.99) the rope keeps only 3-40 % of its strength over a pin: in the data, the fibres on a pin
  reach ~1 while a straight rope breaks with its most loaded fibre at 0.5-0.9 (load sharing
  and progressive failure), so one level cannot serve both.
- With a separate threshold for bends (fitted per rope, full as soon as kd > 0.1): polyester
  within 0.03 of the reference sweep (0.65 / 0.62 / 0.70 / 0.92 against 0.64 / 0.60 / 0.74 /
  0.90 at D/d 1 / 2 / 4 / 8), nylon within ~0.1 (0.27 / 0.59 / 0.86 / 1.00 against 0.41 / 0.62 /
  0.77 / 0.91), steel not (no loss at D/d 8, 0.82 at D/d 4 against 0.59). On a pin the steel
  strand twists (twist x d / lay up to -0.27 in the data), which drives its wire utilisation; the
  chain has no twist to give the network.
So the chain does not run the network for breaks. It uses the reference sweep itself
(`RopeMaterial.bendEff`), which the network only approximated, at no cost per substep.

**What the chain does** (`Chain.bend`, the same in chainGPU.ts):
- Efficiency table per rope at D/d 1-64 (log-interpolated): D/d 1-8 from the 5-seed sweep made
  non-decreasing (polyester 0.64 / 0.60 and steel 0.66 / 0.64 / 0.59 pooled: flat within their
  scatter), D/d 16-64 continued to 1 with the shape of the published curves. Nylon 0.41 / 0.62 /
  0.77 / 0.91 / 0.95 / 0.98 / 1; polyester 0.62 / 0.62 / 0.74 / 0.90 / ...; steel 0.63 / 0.63 /
  0.63 / 0.75 / 0.87 / 0.95 / 1. The shock cord has no sweep: no bend loss.
- A segment is on a bar when its nearest point is within half a rope radius of the surface;
  contiguous segments on one bar form a run, whose wrap is the sum of the turning angles at its
  nodes (both end nodes included). The bar's own D/d sets the bend (the rope conforms to it; the
  chain's discrete curvature cannot resolve a bar thinner than a segment).
- The loss scales with the wrap up to 180 deg (the reference only has 180 deg wraps; assumed
  linear, open item 14).
- Weakest link: the efficiency is relative to the straight rope's break load, the expected
  weakest of all 80 segments, but the 2-3 segments on a bar are on average stronger by
  (80 / run)^(1/M) (~25 % for nylon). Their factor carries (run / m)^(wrap / pi / M), so the run's
  expected break is efficiency x MBL.
- Contacts stay on the nodes. A bar thinner than about two segments is not resolved: a loaded
  rope slides its nodes round it until a segment cuts through and the rope falls off. Three
  fixes were tried on the CPU and dropped, because each one threw a steel rope off the bar or
  snapped it at first touch (9-40 kN spikes from a 1 mm settle):
  - pushing the nearest point of a segment out of the bar (split over its two nodes);
  - keeping the nodes on the side they came from;
  - a node contact distance at which the chord to the neighbour clears the bar.
  Moving a segment's middle out lengthens its neighbours, and a steel rope reads a 0.1 %
  stretch as kN. So the demo bar (6 cm) is about two of its 3.25 cm segments, and the bar tests
  use 161-node chains (12.5 mm segments) with bars of about two segments or more. A thinner bar
  needs shorter segments (or segment contacts that do not shock a stiff rope: open item 15).
  Superseded by wrapped segments ("Thin bars: segments wrapped round the bar").

**Check** (`tools/bar_test.ts`, 161 nodes, U over a frictionless bar, one leg pinned, the block
on the other rising from 1.5 % to 1.3 x MBL over 12 s; break load / MBL, mean of 12 seeds;
the MBL is the expected break of the straight chain):

| Rope | D/d | Bar | Chain | Table |
|---|---|---|---|---|
| Nylon 6 mm | 4 | 24 mm | 0.80 | 0.77 |
| Nylon 6 mm | 8 | 48 mm | 0.90 | 0.91 |
| Polyester 8 mm | 4 | 32 mm | 0.78 | 0.74 |
| Polyester 8 mm | 8 | 64 mm | 0.89 | 0.90 |
| Steel 5 mm | 8 | 40 mm | 0.76 | 0.75 |
| Steel 5 mm | 16 | 80 mm | 0.87 | 0.87 |

- The breaks are on the bar, at strength x factor of the segment that breaks.
- Over a frictionless bar the rope slides as it stretches, so more segments pass over the bar
  than its run (nylon: segments 63-66 break, 15 behind the top).
- With 4 seeds the spread was up to 0.08 (Weibull M 15: one run of ~7 segments scatters
  ~9 %).
- Not resolved (the rope slides through or snaps at first touch): nylon D/d 2 (12 mm),
  polyester D/d 2 (16 mm, 0.71 against 0.62), steel D/d 2 and 4 (10 and 20 mm; 20 mm also at
  256 nodes).
- GPU: same break segment as the CPU, load within 4 % (`gpu-check.html`).
- Demo (6 cm bar, 225 kg, all mouse moves of the hand test): no break. The steel bar scenario
  peaks at 6.95 kN (15.6 before, with the old start shape).

### Steel drop: CPU 13.3 kN, GPU 11.6 kN; slack ropes fed negative reversals (2026-12-18)

Since the secant fix, the steel drop in gpu-check.html (80 kg, 5 cm onto 2.6 m) peaked at
13.3 kN on the CPU and 11.6 kN on the GPU. The weight's drop and rebound were the same.
- The peak was the second catch. After the first catch the steel goes slack, and a bunched
  slack chain has segments shorter than their rest length (strain down to -1 %). The reversal
  tracker recorded these as reversal strains. A rope is not compressed, so these lie outside
  anything the network was trained on.
- The slack motion is chaotic, so the CPU and the GPU (float32) recorded different values
  (-1.0 % against -0.4 % on the same segment). The next catch then ran on different branches:
  the CPU on a reloading branch flagged "unloading" one frame too long, stiffer.
- Solver convergence is not the cause. The CPU at 96 substeps / 12 iterations gives 11.3 kN with
  the old history too, but the history decided which side of it each run landed.

Fix (Chain.updateTension and chainGPU.ts): the history sees a slack segment at its set strain,
max(eps, epsSet).
- Steel drop: 10.52 / 10.52 kN CPU / GPU. The peak is now the first catch, against 10.67 kN from
  the quasi-static energy balance. Rebound unchanged (0.056 m).
- Nylon 5.97 kN and polyester 9.13 kN unchanged, and the CPU / GPU difference over the run fell
  from 0.6 to 0.04 kN (nylon).
- The spurious reversals had also kept the tables rebuilding: network evaluations in the drop
  test fell from 74 872 to 17 421 (nylon) and 272 663 to 82 771 (steel). CPU time per frame fell
  from 3.3 to 0.8 ms (nylon) and from 6.2 to 0.7 ms (steel).
- Settle (osc_test: steel 1000 / 2000 kg, nylon 300 kg), hand test (225 kg, all ropes and
  moves, no break) and bar test unchanged.

The solver's per-iteration secant now probes the learned law without moving its anchoring state
(`SegmentLaw.force(..., commit = false)`). Only the end-of-substep evaluation commits, as on the
GPU, where the anchor is set once per substep.

### Branch conditions in training; two chain fixes it exposed (2026-12-18)

Open item 13. `train.py` adds three conditions to the loss (weight `TR_BRANCH`, default 1; the
model uses 5), at histories sampled from real rows: a maximum em, a reversal er between the set
and em, a strain e between them.

- Unloading starts at the force of the loading it leaves, N(em | em, em, -1) = N(em | loading to
  em). Only on loading rows, whose last reversal is the history of that loading. The first
  version also used unloading rows with a virgin loading to em, which contradicts the data when
  the loading had reversals; it cost fit (steel unloading error 2.1 -> 3.7 %) and was dropped.
- Reloading starts where unloading stopped, N(er | em, er, +1) = N(er | em, em, -1).
- A loop dissipates: N(e | em, er, +1) >= N(e | em, em, -1).

`TR_EVAL=1 train.py` prints the conditions of a trained model. The data obey the first two
(force continuous at a reversal: 312 steel reversals, median jump -0.2 %). They do not obey the
third: in partial loops of the axial cases the reloading force at mid strain is below the
unloading force in 69-89 % of loops (median -5 to -14 % of the force). The set grows during a
loop (creep, ratcheting), which the history inputs do not carry, so at a fixed history the data
look like an energy-creating loop. The condition is a physical constraint the model needs because
it has no creep state, not a fit to the data.

Run `runs/train_v11` (12 000 steps instead of 6 000, weight 5, ~15 min for the four ropes in
parallel on the GPU). Held-out errors against v8 (% of mbl):

| | N v8 / v11 | unloading v8 / v11 | unloading starts above loading v8 / v11 | inverted loops v8 / v11 |
|---|---|---|---|---|
| Nylon ax / two | 1.33 / 1.00, 2.26 / 2.09 | 2.18 / 1.36, 3.09 / 2.84 | 13 / 4 % | 18 / 5 % |
| Polyester ax / two | 1.46 / 1.33, 5.50 / 5.65 | 1.81 / 1.43, 4.45 / 4.84 | 23 / 17 % | 49 / 19 % |
| Steel ax / two | 1.48 / 1.07, 3.90 / 3.56 | 2.10 / 2.18, 5.50 / 4.49 | 72 / 43 % | 78 / 60 % |
| Shock cord pin / two | 0.08 / 0.15, 0.31 / 0.30 | 0.00 / 0.00, 0.25 / 0.31 | 29 / 6 % | 56 / 11 % |

The gaps at a reversal fell 2-5x (steel rms 2.8 -> 0.9 % of mbl). Steel loops are still inverted
in about half of the samples, but by 0.75 % of mbl rms instead of 2.7 %. Without the demo's
anchoring, a small steel loop gave back 9 % more work than it took (v8) and now 0.1 %; nylon,
polyester and shock cord loops are within ±0.2 %. The anchoring stays as a safety net. Loops are
narrower than before: nylon at 8 % +- 1 % dissipates 0.9 % of the reload work (v8 6.3 %), as the
data's partial loops suggest.

Chain checks (v11, CPU = GPU on every case of gpu-check):

- Drops: nylon 5.97 kN, 60 % lost on the first catch (v8 57 %); polyester 9.13 kN, 10 %; steel
  10.38 kN (v8 10.52).
- Settle 6 s after: steel 1000 kg 9.80-9.82 kN, 2000 kg 19.42-19.84; nylon 300 kg 2.86-3.06 kN
  (v8 2.63-3.60); polyester 300 kg 2.86-3.02 kN.
- Hand test 225 kg: 40 of 40 moves without a break. Bars (6 seeds, bar / MBL against the fibre
  table): nylon D/d 4 / 8 0.76 / 0.87 (0.77 / 0.91), polyester 0.79 / 0.93 (0.74 / 0.90), steel
  D/d 8 / 16 0.77 / 0.89 (0.75 / 0.87).

Two chain bugs showed up on the way, both independent of the model version:

- **Stiffness floor.** The chain floors a segment's secant stiffness at the first-loading secant
  where the force reaches 0.1 % of the mbl. The shock cord's curve flattens after that (secant at
  20 % strain about 1/10 of it), so the floor overrode the law: a 225 kg block resting on the
  ground held the cord at 0.35 kN (v8) or 0.82 kN (v10) where the law gives 0.03 kN, and v10 broke
  the cord in the span scenario. The floor is now the smallest first-loading secant up to 30 % of
  the mbl (`stiffnessFloor`, CPU and GPU). Unchanged for steel and polyester; nylon's floor fell
  from 12 to 5 kN per unit strain with no change in its tests.
- **Set table.** The set strain was found by bisection over [0, em], assuming the unloading force
  is positive above the set and zero below. Below the set the network has no data; v11's nylon
  branch after 18 % reaches zero at 9 % and rises again towards zero strain, so the set came out
  as 0 (300 kg settled at 25 % strain with large swings, bar breaks at 1.2-1.3 x the MBL). It is
  now found walking down from em to the first zero force.

### Thin bars: segments wrapped round the bar (2026-12-18)

Node contacts could not hold a bar thinner than about two segments (open item 15). Instead of
contacts along the segment, a segment whose chord would cut a bar now takes the shortest path
round it: tangent line, arc at the rope-centre radius R = bar radius + rope radius, tangent line,
helical along the bar (L = hypot(in-plane length, dz)). Its length is that path; the constraint
gradient is the path's direction at each end (two directions per segment instead of one), so the
direct chain solve, the rate term and the coupling to the neighbours carry over with nrm at the
first node and nrmB at the second.

- A straight segment wraps when its chord passes within R of the axis, or the bar's side of the
  chord flipped in the substep (a fast segment crossing it). The sense is the side it came from
  and stays while wrapped; the angle between the nodes round the bar is continued from substep to
  substep (taken mod 2 pi it jumped by 2 pi when a node rested on the bar). It unwraps when the arc
  closes.
- Path directions are the analytic circle tangents at the tangent points: (T - P) / |T - P|
  is 0 / 0 for a node on the surface and blew up a leg to 2x its length.
- `addBar` sets the rest length of a segment that starts wrapped to its path length (a chord
  through the bar read as a 5 % strain at the first step).
- The bend run of a wrapped segment is its bar; the run's wrap adds the segment arcs to the node
  turning angles (now from the path directions).
- The arc is frictionless; the node contacts keep their friction. Capstan friction on a thin bar
  is not modelled yet (both sides of the demo carabiner carry the same tension).

**Check**, `tools/bar_test.ts`, 81 nodes (25 mm segments), 6 seeds, break / straight break against
the fibre table:

| Rope | D/d | Bar | Chain | Table |
|---|---|---|---|---|
| Nylon 6 mm | 1 / 2 / 4 / 8 | 6 / 12 / 24 / 48 mm | 0.43 / 0.62 / 0.79 / 0.92 | 0.41 / 0.62 / 0.77 / 0.91 |
| Polyester 8 mm | 1 / 2 / 4 / 8 | 8 / 16 / 32 / 64 mm | 0.65 / 0.67 / 0.76 / 0.91 | 0.62 / 0.62 / 0.74 / 0.90 |
| Steel 5 mm | 2 / 4 / 8 / 16 | 10 / 20 / 40 / 80 mm | 0.67 / 0.65 / 0.78 / 0.91 | 0.63 / 0.63 / 0.75 / 0.87 |

- Every bar is held now, down to a quarter of a segment. The chain runs 0-5 % above the table
  (polyester D/d 2: 8 %), inside the 6-seed scatter.
- 161-node set (earlier table): nylon 0.73 / 0.88, polyester 0.79 / 0.95, steel 0.78 / 0.90 (were
  0.76 / 0.87, 0.79 / 0.93, 0.77 / 0.89).
- Unchanged: drops (5.97 / 9.13 / 10.38 kN), settle (steel 1000 kg 9.80-9.82 kN, nylon and
  polyester 300 kg 2.86-3.06 kN).
- Hand test, 225 kg, 6 cm / 2 cm / 1 cm bar, all four ropes: no break, peak at most 2.96 kN.
- GPU (`gpu-check.html`): same break segment as the CPU in every bar case, loads within 1.3 %
  (nylon D/d 2 6.05 / 6.02 kN, steel D/d 2 14.74 / 14.73, D/d 4 14.47 / 14.44); drops, settle and
  hand traces identical. Speed 1 / 64 / 1024 ropes 4.4 / 13.3 / 108 ms per frame (no bars in that
  test; earlier runs 2.2-7.4 / 7.8-11 / 76-104 ms).
- Demo: bar diameter 6 cm / 2 cm / 1 cm (carabiner). Steel over the carabiner, weight raised step
  by step: break at 18.7 kN against the expected 17.5 kN (D/d 2, 118 deg wrap). Nylon stretches
  12 % and the block reaches the ground before it breaks.
- WGSL: `ref` is a reserved word; the shader failed to compile and the chain read zeros. The
  chain kernel now reports compilation errors to the console.

### Learned bending stiffness in the chain (2026-12-18)

The chain had no bending: a steel rope lifted off the ground turned at one node, and a lying rope
folded its slack segments to zero length. It now has a bending stiffness taken from the learned
network.

- **Table** (`bendTable`, `demo/rope/learned.ts`): M(kd) at zero tension, first loading, 13
  points to kd = 1 (quadratic spacing), minus M(0), made non-decreasing. EI = M / kappa:
  nylon 1.5-2.2e-3, polyester 0.009-0.012, steel 0.43-0.56 N m^2 (full-slip 7-wire value 0.53).
  The fibre-level held free bends (settled rows, under 0.2 % of the break load, kd 0.01-0.04)
  give 2.2e-3, 0.011 and 0.57: the tables agree. The shock cord's table is 5e-7 against 5.5e-5
  in its 86 rows (p10-p90 2.4e-5 - 1.2e-4; open item 11), so the cord uses that median,
  linear in the curvature. With 5e-7 a lying cord folded at single nodes. Under tension the
  network gives a nonzero M at kappa -> 0 (it was trained on pin cases where tension and
  curvature come together), so the table is the zero-tension one and the stiffness does not
  change with tension.
- **Constraint** (`Chain.bendSolve`): per interior node C = x_i - (a x_{i-1} + b x_{i+1}),
  a = l2 / (l1 + l2), vector XPBD with K = (EI / lbar) c^2, c = (L0a + L0b) / (L0a L0b), EI the
  secant M(kappa d) / kappa at kappa = theta / lbar. Three node colours (Gauss-Seidel), 4 sweeps
  before each length solve. Nodes next to a wrapped segment are skipped (the bar sets the shape).
- **Compression** (`Chain.solve`): the bending correction slid a node along a segment that only
  carried tension, and a clamped cantilever folded at its first free node (segment -98 %). With
  bending every segment is in the active set; a shortened one (d < -1e-3) pushes only, up to its
  Euler load pi^2 EI / L0^2 (past it the row is released, the segment buckles), and only back
  towards its length at the substep start + 0.1 m/s * h. Two variants failed on the steel drop:
  - holding a released row at the Euler load (a buckled segment pushing with its Euler force)
    kicked the light node next to the 80 kg block by ~0.5 m in a substep: segments collapsed,
    650 kN, the network called thousands of times per step;
  - restoring a shortened segment to its rest length in one substep did the same (~20 m/s).
  Without either the drop is unchanged (10.38 kN).
  A segment shorter than half its length has no Euler cap (still only back at 0.1 m/s): a shock
  cord recoiling on the ground pushed a segment through zero length, which then pointed
  backwards, a collinear 180 deg Z fold. That is a stationary point of the bending term (its
  correction is along the line), and it stayed. A contact keeping nodes i, i+1 and i, i+2 a rope
  diameter apart did not stop it: at 25 mm segments a 6-8 mm floor still allows the fold.

**Check**

- Cantilever (`tools/cantilever_test.ts`), tip drop under self weight, clamped by two nodes,
  against the beam answer from the inverted M(kappa) (default 3 iterations x 4 sweeps):

  | Rope | Length | Beam | Chain |
  |---|---|---|---|
  | Nylon 6 mm | 0.1 / 0.2 m | 1.9 / 29.1 mm | 3.3 / 38.5 mm |
  | Polyester 8 mm | 0.2 / 0.4 m | 8.5 / 127 mm | 11.6 / 136 mm |
  | Steel 5 mm | 0.3 / 0.6 / 1.0 m | 3.0 / 48.4 / 373 mm | 3.8 / 55.6 / 374 mm |

  Short ones with 3-6 segments sag 1.1-1.8x the beam (the first segment's clamp and the
  discretisation); 1 sweep instead of 4 gives steel 1.5-1.9x (20 iterations: within 4 %).
- Lift (`tools/lift_test.ts`), 2 m on the ground, one end raised to 1.5 m: steel, polyester and
  nylon curve off the ground (largest node angle 1.8 / 3.7 / 6.5 deg), length kept to 1e-6.
  Without bending nylon turned 180 deg at one node and shortened 1 %. Shock cord: no lasting
  fold (largest angle 64 deg at 4 s; 180 deg folds for ~0.5 s while it recoils), 3 % of its
  length in buckled segments; in the demo a dropped cord falls in soft loops.
- Unchanged: drops 10.38 / 5.97 / 9.13 kN, settle (steel 1000 kg 9.80-9.82 kN, nylon and
  polyester 300 kg 2.86-3.06 kN), hand test 40 / 40 with no break and with bars at 6 / 2 / 1 cm,
  bar breaks (81 and 161 nodes, 6 seeds) identical to the table of "Thin bars".
- GPU: cantilevers identical to the CPU (55.57 / 135.68 / 38.46 mm), drops, settle, hand and bars
  as before. In the steel drop the slack phase after the rebound drifts apart (CPU float64 against
  GPU float32 in buckling segments): same first peak, rebound and later peaks of 4-6 kN, different
  timing (largest difference at one sample 5.8 kN).
- Cost: steel drop at 1/600 s, CPU 0.8 -> 2.3 ms per step. GPU frame (1 / 64 / 1024 ropes):
  8.5 / 9.7 / 125 ms (earlier 4.4 / 13.3 / 108; the single-rope number varies run to run).
  The kernel now uses ~24.6 kB of workgroup memory (threshold in `gpuChain.ts` 28 kB).
- WGSL: `target` is a reserved word too.

### Capstan friction on bars: stick and slip (2026-12-18)

Before this the rope ran over a bar's arc without friction (node contacts had position-based
friction scaled by their penetration, which a taut rope round a bar barely has), so weights 1.5 : 1
over a bar slid. `Chain.contacts()` (CPU) and the same pass in `chainGPU.ts`:

- A node on a bar turns the rope by phi: its corner (a node resting on the bar) plus half the arc
  of each wrapped segment next to it. Across it the pulls of its two rows may differ by up to
  q = e^(mu phi); the bar takes the difference.
- Coulomb stick and slip, per run of consecutive nodes on a bar (the run sticks or slides as
  one; across it the outer tensions may differ by e^(sum mu phi)). **Stuck:** a node does not
  move in its slip direction t (on a bar its surface tangent, which is defined at a 180 deg turn
  over a thin bar too; the end of an arc off the bar: the rope's direction). Its inverse mass in
  the rope solve is w (1 - t t^T), and its motion along t is taken back before each solve. The
  run starts to slide once the last substep's tensions outside it differ by more than the
  ratio. **Sliding** (towards the higher or the lower indices): across each node the row on the
  side the rope slides towards pulls q times harder (split as sqrt(q) over the node's two rows,
  so lambda stays the rows' mean tension), until the run's mean velocity along t stops or turns:
  stuck again. A run arriving on a bar slides if it moves faster than 1 mm/s, else it sticks.
  The state lives in the node (`v.w` on the GPU).
- Tried first and dropped:
  - the ratio picked from the slip speed (ramped over 1 mm/s, from the last substep's velocity
    or from the iterate). That is explicit friction: it reversed the slip it resisted, the nodes
    on the bar rattled at half the substep rate (+38 / -11 um per substep), the mean friction
    vanished and the rope crept at a steady 20 mm/s with weights 1.1 : 1 on a 3 cm bar
    (e^(mu pi) 1.87). Wider ramps (to 50 mm/s), mu 1, no bending, 12 iterations and strong air
    drag did not change it;
  - a stuck node with no inverse mass at all: it could not follow the rope across its slip
    direction either, the ends of an arc over a 1 cm carabiner (off the bar) fell freely, and the
    demo's steel rope broke at 41 kN while its 225 kg were hung on;
  - stick and slip per node: between two stuck nodes a stiff segment's tension jumped, its
    neighbours slid against the load, and steel 2.1 : 1 over a 10 cm bar never slid.

Check (`tools/capstan_test.ts`: a 4 m rope, 161 nodes, half a turn over a bar, 20 kg on one leg,
the other raised over 1 s to the ratio, then 2 s measured; mu 0.2, e^(mu pi) 1.87; no air drag):

| | ratio 1.1 / 1.7 (holds) | ratio 2.1 (slides) |
|---|---|---|
| steel, bar radius 5 / 30 / 100 mm | 0 mm in 2 s, leg tension ratio = weight ratio | 0.37 / 0.37 / 0.40 m/s^2, leg ratio 1.90-1.94 |
| nylon, 100 mm (ratio 1.5) | -3..0 mm (the legs bounce) | 0.36 m/s^2 |
| polyester, 100 mm (ratio 1.5) | 0..4 mm | 0.37 m/s^2 |

- Expected for ratio 2.1: frictionless the test gives 95 % of the light-rope acceleration (1.22
  against 1.28 m/s^2 at 1.3 : 1; mass scaling). With the legs' own weight the ratio at the bar
  is 1.90 when the weights' is 1.93-1.94, so the chain's friction is ~1.5 % above e^(mu pi), and
  near the threshold that is 0.39 m/s^2 instead of 0.47: within the spread above.
- The demo's bar (`tools/hand_test.ts` set-up: 225 kg, anchor side rising at 27 deg, a 117 deg
  turn, mu 0.25, e^(mu theta) 1.66): settles at weight side 2.21 kN, anchor side 1.33-1.34 kN
  (1.65) on 1, 2 and 6 cm bars, CPU and GPU alike, peak 2.25 kN; frictionless both were 2.2 kN.
- GPU (`gpu-check.html`, 3 cm bar): 1.5 : 1 holds (steel -0.0 mm, nylon 4.0 mm in 2 s; CPU 0.5 /
  4.0 mm), 2.1 : 1 slides (steel 853 mm, CPU 873; nylon 910, CPU 923; leg ratio 1.94 / 2.00 on
  both). Bar breaks (mu 0), cantilevers, hand and drops unchanged. Workgroup memory +2 kB
  (~26.6 kB; the demo asks for 28 kB). Frame 1 / 64 / 1024 ropes: 2.1 / 11.2 / 126 ms.
- Regression (CPU): without bars the solve is bit for bit the one before (lift, cantilevers
  3.8 / 55.6 / 374 mm steel, drops 10.38 / 5.97 / 9.13 kN, settle steel 1000 kg 9.80-9.82 kN,
  nylon and polyester 300 kg 2.86-3.06 kN). Hand test 225 kg: 40 / 40 with no break on the 6, 2
  and 1 cm bars (steel 1 cm broke at 41 kN with the isotropic stuck node; now peak 4.15 kN).
  Bar breaks (mu 0) as before: 81 nodes nylon D/d 1 / 2 / 4 / 8 0.43 / 0.62 / 0.79 / 0.92 of
  straight (table 0.41 / 0.62 / 0.77 / 0.91), steel D/d 8 / 16 0.78 / 0.91 (0.75 / 0.87).
- The order of a product matters: the first version wrote the node update as (w dl) n instead
  of (w n) dl, and the shock cord's lift test (slack, chaotic) ended with a lasting 180 deg fold
  instead of a 64 deg bend; same code, rounding only.

### The axial law on a bar stays the straight one (2026-12-18)

Open item 6 asked whether the chain should give the learned axial law its bend and contact
inputs on a bar (curvature, lay-averaged curvature, pin curvature d / D, contact line load). It
should not, for now. `tools/contact_probe.ts`: first loading, N / mbl at the same strain
straight and on a pin, with the inputs the chain would give (contact load = 1.6 T kd, as
util_probe.ts):

| | nylon | polyester | steel | shock cord |
|---|---|---|---|---|
| bend only (D/d 1-16) | 0.92-1.07 | 0.19-1.51 | 0.06-1.22 | 1.00 |
| bend + contact | 0.71-1.17 | 0.89-7.9 | 0.11-2.0 | 0.52-1.64 |

The reference sim itself (`ml/data/features`, intact first-loading rows on pins against
straight rows at the same strain, 10-90 % of the straight range):

| | nylon | polyester | steel | shock cord |
|---|---|---|---|---|
| pin / straight N | 0.98-1.08 (1.29 at D/d 1, low strain) | 0.8-1.5, mean ~1.05 | 1.2-2.0 below 0.2 % strain (friction locks the pin section), else 0.94-1.15 | 0.93-1.18 |

- So on a pin the reference sim's law is the straight one within ~10 % (more scatter in
  polyester and in steel at small strain, both signs), while the network, given the chain's
  inputs, moves 2-10x: it extrapolates (the chain's inputs are uniform over the wrap, the data's
  vary along it with friction; the contact load is not known in the chain). The straight law on
  a bar is closer to the data than the network's pin response.
- Bending stiffness against tension and the damage inputs stay as they are: a taut rope's shape
  is set by its tension, not its bending stiffness, and the chain has no partial damage state
  (a segment is intact or broken). Breaks over bars keep the reference bend table.

### Polyester energy loss: yarn set and a near-break scenario (2026-12-19)

Open item 12: a polyester drop catch lost 10 % of the energy (nylon 55-58 %), because the
polyester yarn had no set and almost no loop. Target: Feng et al. 2024, new braided polyester
loaded to 35 % of the break and unloaded: peak strain 4.86 %, set 2.53 % (about half of the
strain stays). No first-cycle loss figure for polyester rope was found.

- **Yarn** (`rope_sim/materials.py`, `POLYESTER`): E 15.5 GPa, yield (set) from 0.3 % with half
  the modulus after it, and a Jenkins slip branch (10 % of the load, slip strain 0.4 %; half of
  nylon's, no polyester number found). `ml/scripts/tune_polyester.py`, 8 mm plait, 0.01 -> 0.35
  of the break: first top 4.46 %, set 2.06 %, first-cycle loss 56 % (was 4.80 %, 0.00 %, 2 %);
  bedded cycles 7-11 %; break 8.70 kN (data sheet 8.7). The old elastic yarn stays as
  `POLYESTER_ELASTIC` for the shock cord's sheath, so the shock cord does not change.
- **Bend factor** refit to 0.15 (the bend term scales with E). Reference bend sweep, 5 seeds
  (`bend.py run braid`, tag `_v12`): D/d 1 / 2 / 4 / 8 0.70 / 0.74 / 0.82 / 0.97 +- 0.04, was
  0.64 / 0.60 / 0.74 / 0.90 with the old yarn. No polyester D/d curve was found; these lie
  between the HMPE eye-and-eye and grommet sling tables (literature.md), the old ones near the
  wire-rope curve. The demo table follows the sweep (the dataset's pin cases use the same yarn).
- **Dataset**: the 100 braid cases regenerated (old ones in `ml/data/dataset_braid_elastic/`).
  The cycle targets stop at 75 % of the break, a drop catch goes to ~100 %: the first model
  (v12a) lost 47-53 % from 3-9 % strain but only 14 % from 11.6 % (extrapolating; its set fell
  as the peak rose). New scenario **axhi** (`dataset.py`, last in `SCENARIOS`, so the other
  seeds stay): straight cycles with one to three upper levels at 60-95 % of the break. The
  reference: full unload from 70-74 % loses 47-48 % (from lower levels 36-60 %, the same).
  Five braid cases added (105).
- **Model v12** (`runs/train_v12`: braid retrained, the other three nets from v11). Test N
  error (% mbl) ax 1.70, cut 2.12, free 0.31, pin 3.13, slide 3.96, two 2.43 (v11: 1.33 / 3.79 /
  0.13 / 3.77 / 5.97 / 5.65). Branch gap at an unloading start 1.49 % mbl rms (v11 0.50): the
  loop is now wide, the chain's anchoring takes it. First-cycle loss of the law
  (`tools/firstloop_probe.ts`): 47 / 52 / 47 / 41 % from 3 / 6 / 9 / 11.6 % strain, set 1.3 / 2.9 / 4.1 / 4.7 %.
- **Demo drop** (80 kg, 1.3 m fall on 2.6 m): peak 8.88 kN (energy balance 9.01), rebound
  0.85 m, **loses 47 %** (was 9.13 kN, 10 %). CPU and GPU the same (8.876 kN, 0.849 m); all
  other `gpu-check.html` rows unchanged, frame 1 / 64 / 1024 ropes 2.0 / 9.3 / 126 ms.
- **Regression**: steel, nylon and shock cord unchanged (drops 10.38 / 5.97 kN, settle, lift,
  cantilevers, bars). Polyester: settle 300 kg 2.87-3.02 kN with 2.4 % set (2.86-3.06, ~0 %);
  cantilever 0.4 m 78 mm (beam from the new law 68 mm; was 136 / 127, the yarn is stiffer);
  bar breaks 81 nodes 0.70 / 0.73 / 0.80 / 0.89 of MBL against the table 0.70 / 0.74 / 0.82 /
  0.97, 161 nodes D/d 4 / 8 0.84 / 0.96. Hand test 225 kg: 40 / 40 with no break on 6, 2 and
  1 cm bars.

### Near-break cycles for nylon, steel and shock cord; model v13 frozen (2026-12-19)

- **Data**: five axhi cases each for rope3, steel and elastic (rope3 and steel 1-2 min a case,
  shock cord 25-45 min). Every case ends in a pull to break. Reference first loops: nylon from
  22.8 / 24.3 / 28.7 % strain loses 55-58 %, the unload ends at 12.3 / 13.2 / >18.9 % (set);
  steel stays elastic up to ~0.6 % (78 % of the break; loss ~0), from 1.07 % (21.6 kN) it keeps
  0.34 % set and loses 46 %; shock cord from 94-125 % loses 28-35 %.
- **Fixed test split** (`train.py`): the held-out cases were `case index % 10` over the sorted
  files, so adding a scenario shifted them (axhi sorts between ax and cut): every comparison
  across a scenario change (v12 against v11 for braid) was on other cases. Now the file number
  (`rope3_pin_013.npz` -> 13) % 10. The shock cord has numbers 0-4 only, so it trains with
  `TR_FOLD=1` (fold 9 holds nothing out for it).
- **Same split, with and without axhi** (`runs/train_v13`, control `runs/train_v13c`):
  - nylon: near break the control has no set at all (zero force at 0 %, loss 35-39 %); with
    axhi 11.6 / 12.5 / 15.6 % set, 55-57 % loss. But at small strain the axhi net lost its set:
    from 2 / 4 % peaks zero force at 0 %, loss 27 / 48 % (reference: set ~60 % of the peak, loss
    48-56 %; v11: 0.65 / 2.17 %, 47 / 53 %). In the chain that showed as a bouncing rope over a
    bar (capstan leg ratio 0.7-6 at 1.5 : 1, 20 kg weights) and CPU / GPU drifting apart (drop
    max |dT| 0.44 kN against 0.03, the GPU re-tabulating twice per substep). **Nylon stays
    v11** (`runs/train_v13/rope3` is a copy of v11's; the axhi net is in
    `runs/train_v13_rope3_axhi`). Its near-break gap stays: set 10.4-10.6 % from 22.8-26.4 %
    (reference 12-14 %), zero above ~29 %; the demo's drops reach 67 % of the break.
  - steel: with axhi the set from 1.07 / 1.13 % is 0.35 / 0.39 % (reference 0.34, control 0.16);
    test N error ax 1.12 against 0.97, others within 0.1-0.4; branch gaps wider (unloading start
    2.06 % mbl rms against 0.97), the chain's anchoring takes them. Kept (v13).
  - shock cord: better in every scenario (pin N 0.49 against 0.65, cut 0.18 / 0.23); kept (v13).
- **Regression** (v13 = nylon v11, polyester v12, steel and shock cord v13): drops 10.32 /
  5.97 / 8.88 kN; settle steel 1000 kg 9.80-9.82, nylon 300 kg 2.86-3.07, polyester 2.87-3.02;
  hand 225 kg 40 / 40; capstan holds at 1.5 : 1 and slides at 2.1 : 1 for nylon and steel; GPU =
  CPU on all rows (gpu-check). Steel cantilever 0.6 / 1.0 m 68 / 422 mm (v11 56 / 374: the new
  net's bending curve is softer, the chain follows it). Shock cord lift: a 180 deg fold at node
  17 (v11 64 deg), item 16. Shock cord drop (10 kg, 1 m on 2.6 m) stretches to 206 % with v11
  and v13 alike (item 1).
- **Pre-existing, found here**: the nylon 300 kg settle test decays to +-0.1 kN by 5 s, then a
  kick at ~5.8 s (epsMax 15.07 -> 15.28 %) and a +-0.25 kN oscillation that does not decay over
  15 s; v11 does the same at ~6.5 s, so it is the chain (item 17), not the model.
- The model is frozen at v13 for the showcase phase: model gaps go to the open items, a new
  data / training round only for an error seen in the demo.

### The rate factor kept nylon blocks swinging (2026-12-19)

The nylon rate factor (`timeEffects.ts`, 7 % per decade of strain rate, at most +24 %)
multiplies the whole force at a fixed strain, so any swing of it within a load cycle moves
energy: higher on the way down than on the way up at the same strain, a cycle gains. Settle
test, 15 s (`tools/osc_test.ts`, which now prints the factor's range; variant `notime` turns
time effects off):

| block | before | `notime` | leg mean over >= 0.1 s | + up at once, down over 2 s (kept) | up only at a cycle's start |
|---|---|---|---|---|---|
| 100 kg | settles | +-0.02, decaying | settles | +-0.05 | +-0.05 |
| 225 kg | **+-0.19, never decays** | +-0.015 | +-0.11 | **+-0.01** | +-0.07 |
| 300 kg | **+-0.26 after a kick at ~6 s** | +-0.08, decaying | +-0.2 | +-0.08, decaying | +-0.08 |

- Cause: when a block had nearly settled, the segment-scale jitter made legs of a few ms just
  above the reversal band; the leg-mean rate read up to 0.2 /s and the factor jumped to 1.15 at
  a fixed strain (the kick), and from then on the factor swung with every cycle.
- (The factor was removed on 2026-12-23: "Nylon takes up more in its first fast loading".)
- Fix: the mean strain rate is taken over at least `RATE_T_MIN` = 0.1 s, and the factor
  follows a higher target at once but a lower one only with `RATE_DECAY_TAU` = 2 s
  (`rateFactorStep`; CPU and GPU). Stepping it up only at a cycle's start (passive on paper)
  left +-0.05-0.08 kN at every weight, so the asymmetric filter stays.
- Unchanged: nylon drop 6.03 kN (CPU = GPU, max |dT| 0.011 kN, was 0.031), rebound 0.76 m;
  capstan holds at 1.5 : 1, slides at 2.1 : 1; the full regression and gpu-check rows as in
  "Near-break cycles"; steel, polyester and shock cord have no rate factor.

### No hairpin at one node (2026-12-19)

Lift test (`tools/lift_test.ts`, 2 m of shock cord on the ground, one end raised to 1.5 m and
moved back 0.3 m): the spare length folded flat onto itself at one node, nodes 15-19 lying
exactly on 19-15 (180 deg turn). At 180 deg the bending correction (`a e1 - b e2`) points
along the segments, so it cannot open the fold, and ground friction holds it. `Chain.foldStop`
(and the GPU bending pass) keeps the two neighbours of a node `FOLD_GAP` = 2 rope diameters
apart, a hard one-sided projection along their separation (across the rope in the ground plane
when they coincide); at the demo's segment lengths that allows a turn of ~145 deg per node, so
ordinary bends never reach it. Lift test now: largest turn 43 deg (was 180), length and strain
unchanged. Regression and gpu-check rows unchanged (cantilevers, drops, settle, hand 40 / 40,
bars, capstan). In the demo a dragged-back cord ends in a small round hook instead of lying
doubled.

### The rope no longer passes through itself (2026-12-23)

`Chain.selfContacts` (CPU) and `selfPush` in `src/gpu/chainGPU.ts` (the same rule, per node):

- Every pair of segments is a pair of capsules (nearest points of the two chords). Pairs that may touch
  are listed once per substep; the correction runs in every iteration, after the bending and before the
  lengths, from one set of positions (Jacobi, factor 0.8), equal and opposite. Coulomb friction 0.25
  (assumed: no rope-on-rope source).
- Turns wrapped round the same bar are compared along the bar over the arc they share. Turns that already
  cross on a bar are left alone.
- An overlap that a substep starts with opens at 0.2 m/s or 20 % per substep, whichever is faster. At
  0.2 m/s alone the parts of a tight knot crept through each other (at 5-10 % per substep a nylon knot
  with 8.3 mm segments fell out). It opens before the prediction, without a velocity: see "A coil let go
  comes to rest".
- Neighbours closer along the rope than half a circle of one gap are skipped.
- `Chain.selfGap` is the distance kept: one diameter by default. The demo uses the drawn thickness (thin
  ropes are drawn at twice their size); the bungee has it off (its slack loop is metres wide).

Checks (gap = nearest approach over the distance kept):

- `tools/self_test.ts`, a 2 m rope falling into a heap: nylon 0.00 -> 1.00, shock cord 0.00 -> 0.95, no
  crossings (54 and 4169 without contact).
- `tools/pole_scene.ts`, 2.5 and 3.5 turns, and the rope taken in the middle: nearest 0.85-1.13, no
  breaks, turn on the pole unchanged, peaks as before or lower (nylon 0.77-0.97, polyester 0.63-1.81,
  steel 0.82-2.88 kN).
- `tools/knot_test.ts`, an overhand knot pulled to 500 N: it holds for the 3.3 s simulated in nylon,
  polyester and shock cord (54-110 mm of rope stay in it); without contact it falls out in all of them.
  How far the parts press into each other depends on the segment length: polyester (8 mm) stays at
  0.8-0.97 d; nylon (6 mm) at 0.78 d with 6.3 mm segments but 0.3 d with 8.3 mm. So a knot needs
  segments no longer than about one diameter. A steel knot broke at once: the start curve is far too
  tight for it, so it says nothing. No knot strength is claimed: that is phase 5.
- gpu-check has rows for it: nearest approach CPU / GPU 1.00 / 1.00, 0.99 / 0.99, 0.87 / 0.94 (shock
  cord). A heap is chaotic, so the heaps differ. The other rows still agree.
- Old tools against the previous version: drop, hand, bar, lift, cantilever, osc, pole and tow the same
  text; capstan within its usual scatter; the bungee differs only in its timing line; the cut scene was
  cut off by the time limit before its last line, the lines before it are the same.
- Cost: CPU 0-0.9 ms per 1/60 s frame. The GPU frame for 1 / 64 / 1024 ropes read 3.7 / 12.1 / 179 ms, but
  with the demo open beside it. All laboratory scenes showed 60 fps on the development machine.

**The slack drop had to change** (`dropShape`). Its loop lay in one plane, so the falling loop met the rope
above the weight head on. It used to pass through; now it hooked there (nylon, 0.8 m on 0.8 m: peak 19.8
instead of 5.4 kN). The two legs now hang 4 cm apart sideways, and the loop goes by. Up to 0.5 m the
result is then the same with contact on and off.

- The steel peak then read 21-44 kN depending on that offset. That was an error, not steel: see "Drop
  forces: the mass that was not there".
- Nine drops on learned nylon, 240 Hz: energy back 34, 68, 81, 92, 100 % for drops 1-5 (measured 35 and
  96 % for drops 1 and 4). From the sixth on the peaks are past the break load and mean nothing.

### Different ropes touch each other (2026-12-23)

Two ropes of a scene used to pass through each other. Now a contact between segments of two ropes is computed as
one between two segments of the same rope (`pairContact` in `demo/rope/chain.ts`: same gap rule, friction
0.25, opening of old overlaps without a velocity); the gap is the mean of what each rope keeps from itself.

- **First try, not kept:** each rope solved alone, then the overlaps parted after every substep (positions, and
  velocities with friction). Light touches worked; a rope pulled by hand (600 N) against a loaded one went through
  in 4 of 5 rope pairs. The loaded rope is so stiff sideways that its next solve took the correction back.
- **Kept:** the ropes go through every constraint pass together (`stepTogether` in `demo/rope/ropeContacts.ts`;
  `Chain.step` is split into open / predict / relax / solve / finish for it). A single rope gives the same
  numbers as before to the last digit (hand, knot and self-contact tools).
- **GPU:** a rope is one workgroup, and workgroups cannot wait for each other within a dispatch. So up to 4 ropes
  share one (`parts` in `src/gpu/chainGPU.ts`): laid one after the other with a broken segment between them, each
  with its own constants, network, hand, box, peak and break timer. Limit: 256 nodes together, so the
  four-rope scene went from 81 to 61 nodes per rope. The scene with the classic law beside the learned one
  runs both ropes on the CPU, because the classic law has no GPU form.

Checked, `tools/cross_test.ts` (CPU, five rope pairs; a swing into a loaded rope, a rope dropped over a taut one,
a rope pulled against a loaded one by hand, two loose ropes meeting without gravity): nothing goes through, the
nearest distance is 0.90-1.00 of the gap (0.90: steel on steel under the hand), momentum stays, kinetic energy is lower at the end.
`/gpu-check.html?only=cross`: four different ropes in one workgroup move as each does alone (0.00 mm, same peaks);
touching pairs match the CPU in distance, position and peak; 6.4 ms a frame for the four, 7.8 in a workgroup
each. A single rope gives the same bits as with the old kernel (capstan, drop, heap). In the demo (GPU) four pairs were
wound 1.25 turns round each other: 13.9-14.0 of 14.0 mm.

Limits: a rope is as thick as it is drawn (twice the real radius for thin ropes). Two ropes on one bar are compared
by their chords (no scene has that).

### Weight added to a moving weight comes at rest (2026-12-24)

Steel between two posts, 225 kg: settling peak 8.3 kN at the demo's 24 substeps, 21-46 kN with finer ones, statics
2.5 kN. It looked like a solver far from converged; it was energy from nowhere. The scene starts as a V, the
steel rope springs open and throws up the knot, whose weight is still small because it is raised over 1-2 s. `Chain.hang`
raised the mass and kept the velocity, so the thrown weight gained momentum with every frame, rose (100 kg,
72 substeps: to 0.5 m above the posts, the rope taut upwards at 80 kN) and fell into the rope.

Now the added mass is at rest: the node keeps its momentum, v x old / new mass (CPU `hang`; GPU `setNode` sends the old
mass, the kernel scales the velocity).

| peak while the weight comes on (kN) | before | after | statics |
|---|---|---|---|
| steel, posts, 225 kg over 2 s, 24 substeps | 2.62 | 2.53 | 2.53 |
| the same, 72 substeps | 25.0 | 2.83 | 2.53 |
| steel, posts, hand test (225 kg over 1 s) | 8.28 | at most 3.39 | 2.53 |
| polyester over a bar, hand test | 3.68 | at most 2.37 | 2.2 |

(Hand test: the largest tension of the whole run, the hand's pull included.) The rest of the hand, bar break, capstan and oscillation tests: the
same within 1-4 %, holds and slides as before. gpu-check: GPU as CPU. In the demo steel with 252 kg peaks at 2.92 kN (statics 2.83).
Rounding the V (radius 0.3 m) also took the 72-substep peak to 3.5 kN; not needed any more.

### Weights push each other, they are not walls (2026-12-23, GPU 2026-12-24)

Pushing one 30 kg weight into the next by hand had given a polyester rope a 2.6 kN jerk. `tools/box_push.ts`
(two hanging ropes, one weight pulled 1.2 m past the other by the 600 N hand, 3 speeds x 4 heights) shows it was
worse: set down on its neighbour, the weight broke it (polyester 15-24 kN, nylon 15-124 kN). Old positions of the
boxes were not the reason (the same with none, one and two frames of delay). Each weight and each rope kept out of
the other rope's box as out of a wall, so whatever held the box pushed with no limit, and the box felt nothing.

Now, in `demo/rope/ropeContacts.ts`, with the same rules as rope on rope:
- box on box (`boxPairs`): parted by the shares of their inverse masses, friction 0.6. Alone this left up to
  14 kN (polyester) and 55 kN (steel): with the rope-on-box contact switched off they were gone;
- rope on another rope's box (`boxRopes`): the rope pushes the box back, and an old overlap opens slowly.

| pushed rope, highest peak of the 12 pushes (kN) | before | now |
|---|---|---|
| nylon | 124, broke | 4.6 |
| polyester | 24, broke | 7.5 |
| steel | 0.3 (the held weight stopped dead at it) | 4.0 |

The 7.5 kN is an impact: the weight hits the neighbour's rope just above its knot at 4.5 m/s and loses 2.4 m/s
in one frame (30 kg: 4.3 kN on average over it). Most pushes stay at 0.5-1.5 kN (fibre ropes) and 1-4 kN (steel).
Contact between ropes, drop scene and tow scene: the same numbers as before to the last digit.

The GPU chain has the same contact (`boxPush`, for the ropes of one workgroup; `setObstacles` is left for
walls). Every node sums its own corrections; the weight goes through the nodes near it, picked once per
substep. Going through all of them in every pass cost 8.3 ms per frame for four ropes instead of 6.9 ms (6.4 ms
without this contact). `/gpu-check.html`, a 30 kg weight pushed into its neighbour's:

| pushed into | speed, height | weights apart CPU / GPU, at most | peaks CPU / GPU (kN) |
|---|---|---|---|
| nylon into nylon | 1 m/s, level | 4.5 mm | 0.92 / 0.92 and 0.74 / 0.66 |
| polyester into polyester | 1 m/s, 30 cm up | 1.0 mm | 1.10 / 1.10 and 1.19 / 1.20 |
| steel into polyester | 3 m/s, 10 cm up | 0.2 mm | 1.51 / 1.51 and 1.30 / 1.30 |
| nylon into steel | 1 m/s, 30 cm up | 7.3 mm | 0.74 / 0.66 and 2.14 / 2.12 |

The rest of the page is unchanged. In the four-rope scene, five pushes at 30 kg gave at most 2.1 kN, two at 225 kg
at most 3.4 kN; no break, no overlap.

### A coil let go comes to rest (2026-12-23)

Wound round the pole and let go, the rope trembled on the ground for ever (nylon, 2.5 turns: nodes at
0.7-0.9 m/s, hops of 4-7 mm). Partly there before, made worse by the self-contact. Four causes:

- An overlap opened as part of the contact became a velocity, every substep. It is now opened before the
  prediction (`selfContacts(h, true)`).
- **The main one:** bending was off at every node next to a segment wrapped on a bar. A slack rope folded
  60-70 deg where it left the pole; when that segment unwrapped the full stiffness came back at once and
  flung the node at 1-3 m/s. Bending now stays on there (`Chain.wrapBend`) while the rope is slack
  (T < EI / R^2) and the segment's arc is short (1.3-2.1 rad).
- A shortened segment on the bar sprang back to its length in one substep; it is now held to
  `unbuckleSpeed` like the free ones.
- Nothing but air took energy out of a bend. `BEND_LOSS`: Kelvin-Voigt on the curvature, 0.02 s
  (assumed); off next to a bar when the rope is taut (over 20 N), where it braked a sliding rope.

**Not for steel** (`WRAP_EI`): the second and third rule are for nylon, polyester and shock cord. With
bending on at the bar, steel was thrown off a 2 cm bar (40-100 kN), stuck at 2.1 : 1 on a 3 cm bar where
friction (1.87) lets it slide, and read 44 kN in a coil put round the pole. A limit by EI / R^2 instead of
EI passed the bar and rest tests but not the last two, which only gpu-check has.

**Steel, later the same day:** it now has its bending at the bar once the hand has let it go, with no weight
on it, below about 20 N (`Chain.letGo`, `WRAP_STIFF_T`); ropes that are held or loaded are bit for bit as
before. `rest_test` steel, 1.25-3 turns, 6 s: 1-8 mm/s (1.5 turns: 4-5, was 50-70). By the tension alone (without
"let go") a rope laid tight round a bar threw itself off before its weight came on (100 kN).

Before that: `tools/rest_test.ts`, 1.25-4 turns, 7-8 s after the release: mean node speed 0-8 mm/s in all four ropes,
but for **steel with 1.5 turns, which keeps moving at 50-70 mm/s (nodes at up to 1 m/s)**; it did before
too (90-190 mm/s). Single nylon nodes flicker at up to 60 mm/s (one hop of 7 mm seen). In the demo (GPU), 5 s
after the release: nylon, polyester and shock cord 0.5-3.3 mm/s, steel 0.2 (1.75 turns) and 16 mm/s (2.5
turns, one node still at 0.7 m/s). gpu-check has a row for it. Tried and dropped: sharing node mass among contacts, lower relaxation, bending along the
bar's tangent, bringing the bending back slowly, five times the bending loss.

### A slack rope going taut: segments left long without tension (2026-12-23)

A steel coil of 1.25 turns pulled tight broke at 5 MN, 1.5 turns at a wider radius at 0.6 MN; 1.4 turns read
61 kN and held. Cause, in the length solve (`Chain.solve`): a segment a little shorter than its rest length may only
push. When its neighbours went taut in the same substep they stretched it past its rest length, it was not
allowed to pull, and it ended the substep 3-100 % too long with no tension. The error ran along the
rope and flung nodes at up to 100 m/s.

Such a row now comes back into the active set, pulling from its rest length, if the solution without it
stretches it (CPU and GPU, up to 12 passes, was 8). Substeps with a segment over 3 % long and no tension, in
eight pole runs: 4-123 in the steel and polyester ones before, 0 after. Peaks:

| Pole scene, CPU | before | after |
|---|---|---|
| steel 1.25 turns | 5317 kN, broke | 3.0 kN |
| steel 1.5 turns, wide | 567 kN, broke | 2.1 kN |
| steel 1.4 turns | 61 kN | 2.5 kN |
| steel 1.2 turns | 8.3 kN | 2.5 kN |
| steel 2.5 turns, wide | 6.4 kN | 3.9 kN |
| steel 1.75 turns | 3.4 kN | 3.8 kN |
| nylon, polyester 2.5 turns | 0.94, 1.03 kN | the same |

- Demo (GPU), wound, pulled and let go: steel 1, 1.25, 1.4, 1.5 and 2.5 turns 2.1-5.1 kN, none broke, 2-8 mm/s
  5-6 s after the release; polyester, nylon and cord 0.04-0.9 kN, at most 1 mm/s.
- **Settling peaks went up in two hand-test set-ups** (weight coming onto a slack rope): steel between posts
  4.7 -> 8.3 kN, polyester over a bar 2.4 -> 3.7 kN. Finer steps (48-192 substeps) take both versions to the
  same values, 21 and 3.9 kN, and the new one is nearer: the old low peaks were the error. **Superseded:** all
  these peaks came from the weight's growing mass, see "Weight added to a moving weight comes at rest".
- The same or within about 1 % otherwise: drops, bar breaks, cantilever, lift, settling, tow, cut; bungee
  2.41 -> 2.42 kN. The capstan and pole tests hold and slide as before. gpu-check: GPU as CPU.
- Not the cause, tried first: too few passes (32 changed nothing), bringing stretched rows back.
- Old and still there: a drop started with the rope's two arms exactly on top of each other (polyester, 1 m)
  reads MN; 1 mm apart it does not. The demo starts them 4 cm apart.

### Drop forces: the mass that was not there (2026-12-23)

Two errors, found by refining the step and by an energy balance (work of the segment tensions up to the
lowest point against the weight's lost height).

1. **Mass scaling.** `scaleMasses` gives a taut node enough mass to stay stable, as T h^2 / L0. With 81 nodes
   on 1 m, a caught steel rope carried 21 kg of it at the scene's step (240 Hz) and 344 kg at 60 Hz, next
   to an 81 kg weight. The drop scene's ropes now have 41 nodes (`DROP_N`): 6 kg for steel, 1-2 for the rest.
   Adding the mass across the rope only, with the real one along it, was unstable and is dropped.
2. **Drag on the falling weight.** The chain's velocity drag (0.3 /s, a stand-in for losses of a loaded
   rope) also braked the weight in free fall: 8 % of its energy at 0.5 m. A weight now feels it only as far
   as the rope holds it (`Chain.damp`, GPU the same). The bungee had it off already.

| 81 kg, 0.5 m on 1 m, 240 Hz, unbreakable | peak before | peak now, slack offsets 0-5 cm | energy accounted for | breaks (10 strength draws) |
|---|---|---|---|---|
| nylon | 5.4-5.9 kN | 6.1 | 92 -> 96 % | 0 |
| polyester | 8.5-8.6 | 8.9 | 92 -> 96 % | 6 |
| steel | 21-33 | 30-33 | 63 -> 84 % | 10 |

- Steel without any added mass (960 Hz, 81 nodes, old drag): 29.3-31.6 kN. The slow curve integrated to
  the fall energy gives 28.0; the 37.6 quoted before is not from the rope's own curve.
- So steel (MBL 23.1) breaks at 81 kg and 0.5 m whatever the start shape. At 0.25 m it is a toss-up: 22.2 kN,
  4 of 10.
- Every peak past the MBL is what an unbreakable rope would see: the law is extrapolated there.
- 1 m falls: nylon 9.2 (7 of 10 break), polyester 11.5 kN (10 of 10). With the legs in one plane (offset 0)
  polyester hooked on itself there (1400 kN); the scene uses 4 cm.
- Steel's missing 16 % goes with the momentum rule of `scaleMasses` and the whip of the slack (less at a
  finer step). Other scenes keep 81 nodes; the tow scene's steel peak (4 m rope) is 25-28 kN for 41 or 81
  nodes, 60 or 240 Hz.
- Nine measured drops again, energy back in drops 1-4: learned 44, 73, 97, 109 %, classic 55, 94, 106, 117 %
  (measured 35 and 96 % in drops 1 and 4). **The earlier exact match of drop 1 (35 %) was the drag.**
- No measured drop on thin steel rope found. Two candidates sit behind a robot check. NBSIR 76-1146 and
  J. Res. NBS 35, 417 have since been read: no steel in either, but nylon and polyester (next section).

### Drops of spliced lanyards: the ropes differ more than the method errs (2026-12-23)

Data in [literature.md](literature.md), "Spliced lanyards"; tool `tools/lanyard_drops.ts`. These are the first
measured drops here without knots. Mean peak against measured, as a share of the break load:

| | method: slow curve of the same rope | ours, weight scaled by break load | ours, scaled by stretch at break too |
|---|---|---|---|
| 1/2 in nylon | 1.09 | learned 1.21, classic 1.24 | 0.90, 0.94 |
| 5/8 in nylon | 1.17 | 1.36, 1.41 | 1.02, 1.06 |
| 1/2 in polyester | 0.93 | 1.11, 1.07 | 0.59, 0.64 (not a fair scaling, see below) |

- **Method.** Predicting a drop from a slow pull is 9-17 % high for nylon (PMI's 39 drops, not nylon alone: 14 %)
  and 7 % low for polyester. NBS used no rate term; ours raises nylon's force further. Nylon takes up
  more energy in a fast pull than in a slow one (1945 paper: 12-20 %), which a pure stiffening cannot give.
- **Rope.** Our nylon breaks at 31 %, these at 39-53 %. Ours follows its own datasheet (Marlow, 20 %
  at half the break load), so this is another product, not an error. It explains most of the 21-41 %.
- The second scaling assumes curves of the same shape. The polyester lanyards' curves are far more curved
  than our braid's, so they hold less energy than break load x stretch says; the row shows only that.
- Classic and learned differ by 2-5 points. This data cannot rank them.
- Nothing changed in the model or the demo. No retraining follows from this.

### The fold rule ate the rebound (2026-12-23)

Against nine measured drops ([literature.md](literature.md), "Nine drops") the learned nylon gave
back 4-6 % of the first drop's energy (measured 35 %) and a third too little later. The law alone,
without the chain (`tools/redrop_law.ts`), was right (46, 73, 97-101 %), and so was the chain with
bending off. The cause was `foldStop` above: 2 rope diameters is a turn of ~145 deg only for
segments of ~3 diameters or more. With 1 cm segments of 6 mm nylon it allowed 106 deg: three-node loops
(~340 deg) of the falling slack rope could not open when it went taut, locked, and let the tension
drop from 2.8 kN to 0 in mid-catch. The gap is now the smaller of 2 diameters and 0.64 segment
lengths (`FOLD_GAP_SEG`, ~143 deg), CPU and GPU.

- Energy back, drops 1-9 (33.8 kg, 0.8 m on 0.8 m, 480 Hz): 35, 63, 80, 86, 91, 94, 94, 91, 92 %.
- Tried and dropped: the rule off or on the ground only (the lifted cord folds or is flung about),
  the rule off for taut segments (no difference).
- Same output as before, digit for digit: drop, hand, bar, lift, cantilever, capstan, osc, pole, cut and
  bungee tools, the tow scene, and the drop scene at 0.25 and 0.5 m. At 1 m (80 kg on 1 m) nylon goes
  from 8.58 to 8.60 kN and polyester from 12.42 to 11.17 kN (rope caught at speed: 11.62). The shock
  cord's tow and drop scene runs time out, before and after the change (table builds past 140 %).
  In `redrop` (81 kg, 0.5 m on 1 m) the first drop is the same; learned nylon drops 2-4: 8.00, 11.06,
  10.61 kN, all past the break load after the second, so only the first two mean anything.
- gpu-check had no slack start with short segments, which is why this went unseen; it has one now:
  CPU 5.430 / GPU 5.429 kN, rebound 0.373 / 0.373 m.

### Showcase visuals and the compare scene (2026-12-19)

- Rope drawn as one smooth tube (`demo/rope/ropeMesh.ts`): uniform Catmull-Rom through the
  nodes, 4 rings per segment, 12 sides, parallel-transport frames seeded from the previous
  frame (no flipping), rebuilt on the CPU each frame (~4.2k vertices per rope). A broken segment
  ends both pieces with a flat cap. Procedural surfaces per construction, drawn into 128 x 128
  colour and bump textures: three-strand nylon with a tracer, 16-carrier braided polyester, the
  six outer wires of the 1x7 steel strand, the shock cord's braided sheath. The texture runs
  along the rest length (a stretched rope shows its lay stretched) and its repeat is scaled with
  the drawn radius (the rope is drawn at 2x its real radius), so the lay angle stays.
- "gerilim rengi" switches to the tension / local strength colouring (vertex colours, with the
  surface relief kept); off by default.
- Scene: ACES tone mapping, a RoomEnvironment PMREM at 0.35 (reflections on the steel), sun
  with 2048 soft shadows, a floor that takes them, fog.
- "Dört ip yan yana": the four learned ropes on one beam under the same weight slider, with a
  table of tension, % MBL, stretch and peak. At 225 kg: nylon 11 %, polyester 3.5 %, steel 0.1 %,
  shock cord stretched ~52 % with its block on the floor. Raised to 1089 kg: nylon breaks at a
  peak of 7.6 kN, polyester at 8.1 kN, steel holds at 10.7 kN (46 % MBL).
- Frame time with the pane in view: 16.6 ms (vsync) for one rope and for the four GPU ropes,
  worst frame 19.4 ms.

### Drop scene (2026-12-19)

"Drop": the four learned ropes, 1 m each, the weight (81 kg by default) held for
0.8 s at 0.25 / 0.5 / 1 m above the point where its rope comes taut, the rope hanging below it in
a loop (`demo/rope/dropShape.ts`), then let go. The table gives the peak anchor force, peak /
weight and whether the rope held.

- **Time step.** The catch lasts milliseconds. At the preview's 1/60 s frame (24 substeps,
  0.7 ms) the peaks are off: 81 kg, 0.5 m on 1 m, CPU chain, `tools/drop_scene.ts`
  (DS_HZ = steps per second):

  | Hz | nylon | polyester | steel (unbreakable) |
  |---|---|---|---|
  | 60 | 5.37 | 6.33 | 65.8 |
  | 120 | 5.85 | 8.74 | 37.7 |
  | 240 | 5.88 | 8.58 | 25.1 |
  | 1200 | 5.86 | 8.58 | 29.7 |

  (kN.) The scene runs in slow motion x4 (a quarter of the frame per frame, the same cost),
  which is converged for the fibre ropes at all three falls (240 against 1200 Hz within 1 %);
  the steel rope's unbreakable peak scatters (25-51 kN) but it breaks the same way at both
  (holds at 0.25 m at ~22 kN, breaks at 0.5 and 1 m at its strength). The other scenes are slow
  loads and keep real time.
- **Slack start against the validated set-up** (rope straight, weight given the catch speed,
  `demo/gpuCheck.ts`): the slack start gives 4-7 % lower peaks for the fibre ropes (nylon 5.88
  against 6.20 kN at 0.5 m; 4.18 / 4.37 at 0.25 m; 8.75 / 9.39 at 1 m), the falling loop of rope
  taking part of the energy.
- **In the demo (GPU, x4):** 81 kg, 0.5 m: nylon holds at 5.90 kN (7.4 x the weight, stretched
  18 % afterwards); steel breaks at 24.9 kN (31 x); polyester peaks at 92 % of its MBL and
  breaks on the demo's strength draw (it held on the tool's seed: the peak is at ~95 % MBL);
  the shock cord stretches until the weight reaches the floor (0.48 kN), past the ~140 % strain
  where the model's known gap starts (item 1); the panel says so. 60 fps, worst frame 23 ms.

### Classic and learned side by side (2026-12-21)

Scene "Classic / learned": the picked rope twice in the drop set-up, the classic
rope-level law (`demo/rope/materials.ts`: a curve fitted to the same product, set a fixed
fraction of the peak strain, no bending stiffness or rate) on the left, the learned one on the
right. "Drop again" lifts the weights back to the start shape and drops them again with the
history kept (`Chain.place`, `ChainGPU.place`; the GPU rope's peak restarts and a readback in
flight is dropped); it works in the four-rope drop scene too. The table gives the peak of this
drop, the earlier peaks and the rebound of the weight. `tools/redrop.ts` gives the same on the
CPU chain with unbreakable segments (81 kg, 0.5 m on 1 m, 240 Hz, peaks of drops 1-4, kN):

| rope | classic | learned |
| --- | --- | --- |
| nylon | 5.84, 7.39, 8.05, 8.35 | 5.88, 8.06, 9.21, 10.12 |
| polyester | 7.87, 8.93, 9.27, 9.35 | 8.49, 10.19, 10.32, 10.37 |
| steel | 21.4, 22.7, 23.9, 25.0 | 23.8, 30.4, 28.6, 27.9 |
| shock cord | 2.47, then 2.05 | 0.47 (weight on the floor, item 1) |

- The first catch is the same within ~1 % for nylon (both fitted to the same product); the
  learned rope rebounds less (28 against 35 cm: the first loading loses more energy).
- On later drops the learned rope stiffens more (nylon +72 % by the fourth drop, classic +43 %);
  the classic law reloads on one straight line from the set. Checked on 2026-12-22 against nine
  measured drops on a 3-strand nylon rope ([literature.md](literature.md), "Nine drops"): the
  learned nylon matches the first drop's energy and the rise of the peak, the classic law gives back
  too much on the first drop and rises too little, but is closer on the energy of the later drops; climbing ropes (UIAA multi
  drop) show the impact force rising over successive drops.
- Steel: before the drop the classic rope hangs as a 6 cm hairpin (no bending stiffness), the
  learned one opens the loop to 25-35 cm (`loopshape` check, CPU, 0.8 s hold). The classic steel
  rope keeps gaining set (1.2 to 4.5 % over four drops, elastic-plastic with a 3 % slope), the
  learned one stays at ~0.6 %.
- Shock cord: the classic law has a hand-made sheath lock past 150 % (it catches at 2.47 kN), the
  learned one has the known gap past ~140 % (item 1). The panel says so.
- In the demo (learned on the GPU, classic on the CPU): nylon 5.85 / 5.90 kN, rebound 35 / 28 cm,
  as the tool; with the real strengths the classic nylon broke on the second drop at 7.20 kN,
  the learned one on the third at 8.24 kN (the weakest of 80 segments: Weibull draws). At 81 kg
  and 0.5 m polyester breaks on the first drop with both laws and steel is at its strength;
  0.25 m or a lighter weight shows more drops. No console errors; the control row now wraps in
  a narrow window (the button was off screen).

### Cut ropes in the chain (2026-12-21)

Scene "Kesik ip (yük artar)": the picked rope twice on the beam, the right one cut in the middle
(one segment, `Chain.cutSegment`), the weight raised from zero to 1.3 x MBL in 14 s until both
break. The cuts offered are those of the fibre-level cut tests ("Cut tests at the QS speed"),
by their load-weighted fraction c (`CUTS` in `demo/rope/materials.ts`). The shock cord has no
cut cases and gets no cut.

- **Break load of the cut section from the model** (`cutTable` in `demo/rope/learned.ts`): first
  loading of a slab with cut = brk = near2 = near8 = near32 = c (the slab at the cut); it breaks
  where the utilisation network's largest fibre utilisation reaches its value at the intact break
  (where the force reaches the MBL). Model / fibre test: steel 1 / 2 / 3 outer wires 0.87 / 0.75 /
  0.57 against 0.84 / 0.70 / 0.53; nylon three yarns of a strand 0.78 against 0.73, a whole strand
  0.62 against 0.68, one yarn 0.93 against 1.03 (the test's cut yarn recovers within ~10 cm, so
  the section is not the weakest place; the model says 0.93); polyester one / two cover strands
  0.95 / 0.91 against 0.99 / 0.98, a core yarn 0.83 against 0.90 (the model's known 4-6 % at cuts,
  caveat). So the model is within ~7 %, high for steel and low for polyester.
- The classic laws take the uncut share of the fibres (1 - c); the scene says which rule is used.
- **In the chain:** the cut segment's strength is multiplied by cutEff(c) and by the weakest-link
  size factor (1 / m)^(1/M), as the bar loss: one segment is on average stronger than the rope.
  Only the strength changes; the model gives the cut section 3-15 % less force at the same strain,
  which on one segment of 80 does not show. `tools/cut_scene.ts` (CPU, 6 strength draws, the
  demo's ramp): the cut rope breaks at the expected load within 1-4 %, at the cut in 5-6 of 6 (3
  of 6 for one polyester cover strand, 0.95, where the rest of the rope competes); intact ropes at
  0.965 MBL (0.73-1.13). Demo (GPU): steel two outer wires 17.47 kN at the cut (expected 17.29),
  intact 22.29; polyester core yarn 7.56 (7.45), intact 8.67; classic nylon, a strand cut, 5.59
  (5.55), intact 8.01.
- The table is built on first use (bisection, ~0.1 s per rope): built at load it took the
  learned materials from 2.7 s to 7.5 s.

### Weights as boxes, and the side a break goes to (2026-12-21)

After a break in the cut scene the lower piece fell into its own steel block and stood on it
straight up. Two causes:

- **The box was drawn, not simulated.** The weight's node only had a ground contact of half the
  block's side; the rope went through the block. Now the block hangs under its node (the knot a
  rope radius above its top face, drawn there too: Chain.boxDrop), and the rope keeps out of it,
  pushed out through the nearest face with the ground friction. A first version let the two
  nodes next to the knot into the block; they dipped in while the third was pushed up, a kink
  that took the steel span's settle peak from 6.90 to 11.99 kN (now 6.42). The slack loop of the
  drop scenes starts through and under the block; a falling block caught it there and hung on
  it (steel 166 MN). So a node meets its own block only once it has been above it (boxClear; on
  the GPU in the node's x.w). Other ropes' blocks are obstacles too (Chain.obstacles), for the
  rope and for its own block; set every frame from where they are at its start, on the GPU from
  the read-back, a frame or two old. (Ropes touch each other since 2026-12-23: "Different ropes touch each other".)
- **A line has no side.** At a break the stored strain energy goes along the rope (the recoil of
  the two pieces), and that is the chain's own physics. A rope hanging straight down then falls
  straight down, and its piece stands on the block as a perfect column: unstable (the knot is a
  pin) with nothing to tip it. In a real rope the fibres on one side of the section go first and
  the ends part to that side. Which side is not known to a line, so it is set per segment (golden
  angle along the rope, reproducible), and its size is only a seed: equal and opposite impulses
  on the two ends (momentum kept), each moving a rope node by 0.05 m/s. A first version gave both
  ends 0.5 m/s in the same arbitrary way; it was replaced as it was a made-up motion, not a seed.
- Break loads unchanged (cut scene, GPU: steel two wires 17.47 kN, intact 22.30; four-rope drop
  nylon 5.90, polyester 8.21). gpu-check: CPU and GPU the same on every line.

**A rope that broke in several places at once** ("like glass", steel in the four-rope scene).
Logging every break (2500 kg ramp, CPU and GPU, six seeds) found four causes, none physical:

- **Blocks grown into each other.** At 0.55 m apart the 1.8 t blocks (0.62 m) overlapped; the
  push-out of the neighbour's block moved a whole stretch of the rope in one step and steel broke
  at segments 70-79 together. The ropes are 0.8 m apart now (the 2.5 t block is 0.68 m).
- **A growing block kicks.** A block grows with its weight, and a contact is a position
  correction: on the floor the few mm a frame came out as ~5 m/s in one substep. A landed block
  bounced 1.3 m; the shock cord's, lying there through the ramp, was thrown 36 m and broke the
  cord at the pin on its way (segment 0 of nylon and polyester too, at 327 kN). The rope lying
  on a block's top was flung off at ~14 m/s and broke next to the knot. Now a substep's starting
  penetration (block below its resting height; a node inside a block) is removed without a
  velocity (Chain.startContacts, on the GPU before the wraps): only motion pushes into contact.
- **Two segments due in one substep** both went. Now only the most overloaded breaks, and the
  others' overload counts start again.
- **The scaled wave.** The node masses are scaled up with the tension (scaleMasses), so after a
  break the unloading crosses the rope in 7-15 ms instead of 1-2 ms; a fast-loaded nylon kept
  loading at its other end and broke there too, 3 % above the first (3 of 6 seeds). For 0.1 s
  after a break nothing else in the rope breaks (BREAK_HOLD).

After: one break per rope in all six seeds and in the preview (CPU and GPU), landed blocks stay
at their resting height (0.69 m at 2.5 t). Regression against the commit before the blocks:
drop, bar, lift, cantilever, oscillation and cut scene the same; steel span settle peak 6.90 ->
6.42 kN; capstan steel 2.5:1 no longer breaks when its weight lands, nylon 1.5:1 ratios steadier
(1.13-1.78 against 1.13-1.82); the steel catch of a slack loop onto the block peaks 31.7 -> 34.7
kN (drop scene, 0.5 m) and 23.8 -> 27.4 (redrop #1), under the energy estimate of 37.6 and as
chaotic as before; the shock cord's block now reaches the floor (catch 0.44 -> 0.38 kN).
gpu-check the same on every line.

### Vertical poles and the pole scene (2026-12-21)

A bar can now stand upright (`vertical: true`): its x, y are then the axis in x and z, z0..z1 its
extent in y. The bar code works in the bar's frame (Chain.barAxes: in-plane x and V, axis A; on
the GPU inP / axP / fromP with the flag in bar slot 6), at every place it used xy / z: wrap start
and arc, node contacts (a block's offset applies along y: across a bar, along a pole), the
capstan corner and slip direction, and the bend factor. The capstan corner now counts the turn
round the bar's axis only, not the 3D angle: a steel coil sagging down a pole counted 645 deg for
525 (q 9.5 against 6.6, it held at 9:1). On the planar capstan test this is the same bit for bit;
with the small out-of-plane motion of the tests the ratios move by <= 0.1.

tools/pole_test.ts (capstan round a pole, 1.5 turns, mu 0.2, q 6.59, legs over a frictionless
pulley): 4:1 holds for nylon, polyester and steel; 9:1 slides at 0.7-1.0 m/s^2 against 1.52
expected, the same shortfall as on a horizontal bar (sliding friction ~1.1 x the static one).
gpu-check carries it (CPU = GPU).

**A GPU bug it found (since the blocks commit):** the GPU took a weight's block from any node
with a block-sized radius, written by whichever thread came last. The capstan test hangs a weight
on each end, so its block (and its contacts and lift) came from either end at random: steel
2.1:1 held on the GPU (0 mm) and slid on the CPU (869 mm), leg ratios 0.52 against 1.93. The CPU
now tells the GPU which node (Chain.boxNode, rope word 7); capstan and pole lines agree again.

**The pole scene** ("Round a pole"): a 3 m rope tied to a stake on the ground, a 10 cm pole
(mu 0.25); the hand moves on a level plane 0.5 m up and carries the free end round the pole or
swings it. The panel shows the turn on the pole, the tensions on the stake side and the hand side
and e^(mu phi). Scripted run (tools/pole_scene.ts; the demo with ?debug drives the hand in
simulated time): 2.5 turns then a pull at the hand's 0.6 kN leaves the stake side at 60-90 N for
all ropes (ratio ~7-10, well inside e^(mu phi)); peaks during the fast pull: nylon 1.4, polyester
1.5, steel 10.9 kN, shock cord 0.05.

The scene has no weight on the end: a held block with the rope hanging under it pushes the rope
next to its knot out round the block's edges (the knot sits on the top face, a segment is shorter
than the way round), and a steel rope swung by a 2 kg end broke next to the knot at 400 kN (also
with no pole friction at all).

### Letting go of a coil; locked coils (2026-12-21)

**Polyester broke when a taut coil was let go** (demo, 2 turns pulled tight then released; not
every time). Scripted, 2.5 turns: after the release one wrapped segment read 4.3 kN with both
neighbours at 0 and its nodes left at 15 m/s. The solve's active-set loop releases rows that
would push past their cap (a rope only pulls); it released, through the coupling with a pushing
neighbour, a row that was itself 12 % long next to one 13 % short, and nothing took it back. Now a
pass releases the rows that are not stretched first and a stretched row only when no other row
is due (CPU solve; GPU: flagS, the same order). Polyester 2.5 turns: peak 4.26 -> 1.58 kN, nothing
after the release; in the demo (GPU) 2 turns let go at 1.5 s held at 1.4 kN, nylon 1.0 kN.

**A stuck coil holds inside too.** The capstan check of a stuck run compared only its outer
tensions; a section inside it could stay far above both (steel: 13.4 kN between stuck nodes with
0.6 / 0.9 kN outside, node ratio 1.1). Now the tightest segment of a stuck run may exceed each
outer tension only by the friction between them, else that side slides towards it (contacts();
the GPU run code the same). Peaks while a coil is pulled at the hand's 8 m/s (CPU, kN, 1.25 / 1.5
/ 1.75 / 2 / 2.5 turns; before -> after, the latter with the two-substep peak below): nylon 0.6 / 1.2 / 2.3 / 1.5 / 1.3 -> 0.7 / 0.8 / 0.9 /
1.0 / 0.9; polyester 1.7 / 3.9 / 2.9 / 2.5 / 1.6 -> 1.0 / 1.0 / 1.2 / 1.3 / 1.3; steel 13.4 / 4.3 /
10.1 / 5.8 / 10.9 -> 25.0 / 1.7 / 1.6 / 4.1 / 2.9. No run broke, in a 12-run steel sweep (grab
times 0.7-1.9 s) or in the demo (GPU and CPU). Tried and dropped: letting a stuck node slide
between iterations when its rows differ past its ratio (steel 1.5 turns 68 kN).

**Peaks count a tension held two substeps.** A wrapped segment between two stuck nodes moves
almost only through its own stretch: pulled hard, steel at 1.25 turns read 114 kN for one
substep (0.7 ms) with the hand at 0.6 kN. The break rule (3 substeps) never counted such a spike;
the peak shown (Chain.peak, the GPU rope peak) now takes min(this substep, the last) as well.
Steel at 1.25 turns still holds 25 kN for two substeps (item 18).

**Held in the middle and wound close round the pole, a rope broke at MN** (demo; scripted with
tools/pole_scene.ts PS_GRAB=40, the hand 6 cm or less from the axis: polyester 1-2 turns and
steel 2 turns broke at 0.2-10 MN). A segment buckled to 0.3 mm next to the pole: its two nodes
nearly coincide, so the start-of-wrap test saw its chord "cross" the axis, and the sense from the
old chord gave an angle of 2 pi - 0.005 between them, a wrap of almost a full turn (10.8 x the
segment's length). The solver then pulled the nodes apart round the pole. A chord that sweeps over
the axis within a substep starts a wrap of at most a little over half a turn, so a start beyond
1.5 pi is now no wrap (CPU and GPU). Afterwards no break in 24 middle-grab runs (four ropes, 1.5 /
2.5 turns, grab at nodes 20 / 40 / 60, hand 5.5 cm from the axis) or in 14 more at 4 and 6 cm;
the demo (GPU) held as well.

The demo's pole panel measures the turn from the chords seen from above (the GPU chain does not
read the wrap state back; it showed 0.4 turns for a coil of 1.2), as tools/pole_scene.ts does.

### Towing scene (2026-12-21)

A vehicle pulls steel blocks (sleds on the ground, friction 0.6) on 4 m ropes that lie slack on the
ground with 0.5 m more rope than the straight way (demo/rope/towShape.ts). The vehicle waits 1 s,
speeds up at 3 m/s^2 to the picked speed (1, 2 or 3 m/s), runs 7 m and brakes. The hitch is the
hand mechanism made rigid (stiffness 1e8 N/m, no force cap; the GPU chain takes both from the CPU
chain when it is built), 0.5 m above the ground. Mouse grabbing is off in the scene. Each rope
keeps out of the other ropes' blocks as in the compare scene.

tools/tow_scene.ts (CPU chain; peak tension with unbreakable segments, then the same run with the
real strengths):

| block, vehicle | nylon | polyester | steel |
|---|---|---|---|
| 306 kg, 2 m/s (default) | 4.92 kN (55 % MBL), held | 6.77 (75 %), held | 23.1 (100 %), broke with 3 of 4 strength draws |
| 400 kg, 2 m/s | 6.28 (71 %), held | 8.39 (93 %), broke 2 of 4 | 25.7 (111 %), broke 4 of 4 |
| 500 kg, 2 m/s, 60 / 240 Hz | 7.67 / 7.55 | 9.71 / 9.60 | 28.7 / 27.4 |

60 Hz (the demo's frame, 24 substeps) is within 1-5 % of 240 Hz, so the scene runs in real time
(the drop scene needs its slow motion because the catch lasts milliseconds; the snatch here lasts
0.1-0.5 s). The demo on the GPU at 306 kg: nylon 4.99, polyester 6.88, steel 23.51 kN, within 2 %
of the CPU tool. The nylon rope stores the snatch and throws its block forward (2.9 m/s against
the vehicle's 2), the reason kinetic recovery ropes are nylon; steel stops the block in a few cm.

The shock cord is not in the scene: it cannot drag a block heavier than ~240 kg (its MBL over the
friction), and past 140 % strain (open item 1) it held 0.1 kN at 150 % and 0.5 kN at ~200 %
instead of breaking.

### Bungee jump (2026-12-22)

A person leaps from a bridge, 50 m above a river, on a 15 m bungee. The earlier note that this scene
is blocked by the shock cord gap (open item 1) had never been measured and was wrong: at 2 kg per
8 mm cord the largest strain is 127 %, below the 142 % the model was trained to.

- **Cord:** a bundle of n parallel 8 mm shock cords. One is simulated with m/n at its end, forces are
  multiplied by n; that is exact as long as the cords share the load equally. By default n follows the
  weight (at most ~1.55 kg per cord), which keeps the strain in the trained range from 45 to 200 kg.
- **Jumper:** 14 jointed parts (third version, below). The figure shows them; nothing is animated.
- **CPU chain, not GPU:** the camera travels with the jumper at up to 18 m/s, and the GPU chain's
  positions arrive one or two frames late, unevenly. The chain itself was not changed.

**Second version, same day** (`demo/rope/bungeeSim.ts`). The figure lagged in the following
camera as the cord tightened, and the bounces were not those of a real jump:

- **Drag.** The chain's general velocity drag (0.3 /s, a stand-in for rope damping) acted on the
  jumper: 0.5 g at 17 m/s, three to four times real air drag. It is 0 here; the body has quadratic
  drag, CdA 0.45 m2 at 75 kg (an estimate, not measured on a jump). Without it 80 kg on 40 cords fell
  to 14.1 m instead of 19.5 m and came back to 36.1 m instead of 29.6 m, so the first version's
  bundles were too thin for the trained range.
- **Loss of the later bounces.** Integrated over full cycles, the learned law loses 32 % on the first
  and 0-1 % on a repeated one; the fibre model loses 17 % on repeated cycles. From the first turning
  point on, a friction of 9.3 % of the cord force opposes stretching and shortening (17 % a cycle).
- **Take-off speed.** The hand's path ended inside the last held step, so the body was let go too
  slowly, and more so with finer steps (sideways reach at the first low point 3.0 / 2.4 / 1.3 m at
  60 / 120 / 240 Hz). Now set at the release: 3.6 / 3.5 / 3.5 m, and every turning height and time
  over 24 s agrees within 0.1 m and 0.1 s between the three.
- **Bounce and swing trade energy.** After ~12 s the bounces grow again (27 to 28.4 m). Not an error:
  a leap without sideways speed just decays, and a separate model (point mass, massless cord with the
  same law, 0.2 ms steps) does the same. The cord bounces about twice per swing, the resonance of a
  spring pendulum. That model and the chain, 75 kg / 50 cords: low 18.5 / 18.8 m, high 35.4 / 33.9 m,
  low 23.2 / 22.8 m, sideways 4.2 / 3.6 m at the first low point.
- **Lag.** Two causes. A physics step takes 4-5 ms with the cord slack but 14-17 ms while it
  tightens (new loading histories, new force tables), more than a frame; the first version's note of
  3.9 ms was a mean over mostly slack time. The physics now runs ahead in a worker and is shown
  between its steps: no frame waited for it in a 20 s jump. And the camera's smoothing trailed by an
  amount that depended on the frame time (15 cm at 18 m/s between 16 and 33 ms); now exact.
- **Past the trained range, to the break.** NOT learned (`lockedCord`): the fibre pulls up to 185 %,
  then a straight line to the maker's 1.11 kN per cord. The bundle can be made thinner than the
  weight asks for; it breaks from 10.5-11 kg per cord (10 cords: 110 kg), for four strength seeds
  and at 60 and 240 Hz. The one cord's weakest segment is set to the mean break load: it stands for
  the bundle, where the cords' scatter averages out. With a single cord's random strength the same
  bundle broke under anything from 60 to 110 kg, depending on the seed.

**Third version, same day: a jointed body** (`demo/bungee/ragdoll.ts`). Three faults: the arms and trunk
looked like a statue's, the body flapped to and fro like a fish, and 180 kg on 20 cords did not break
although the panel said "about 10 kg":

- The figure was one rigid bar turned about the ankles by the cord force, with a hand-made pose on
  top. It swung +-15 to 25 degrees about the cord at ~1 Hz and still did after 20 s: a bar on a
  light ring has no way to lose that energy.
- **Now:** pelvis, spine, chest, head, upper arms, forearms, hands, thighs, shins; masses after
  de Leva 1996, weight above 75 kg mostly on the trunk; XPBD rigid bodies, 32 substeps; ranges of
  motion, passive damping, and muscles with limited torque that pull towards what a jumper wants
  (arms ahead in free fall, loose while the cord pulls). Drag and water act on every part. Stiffness,
  damping and wishes are estimates. The push-off is kinematic, feet on the edge.
- **Coupling, both ways:** the chain's end carries the body's mass for one step; the momentum the
  cord gave it goes to the ring (4 % of the weight) as a force; the ring's new place and speed go
  back to the chain. 60 and 240 Hz agree: centre of mass 17.5 / 17.6 m, 33.4 / 33.4, 21.2 / 21.3,
  28.9 / 28.9. The angle between legs and cord falls to 2-6 degrees after a few bounces. A coupling
  with the ring's measured effective mass was tried and dropped: it added energy (180 kg came back
  to 39 m) and depended on the step. After a break the piece on the ankles only follows the body.
- **Break:** every bundle held up to 9 kg per cord and broke from 10 on (10, 15, 20 cords, four
  seeds, 60 and 240 Hz; between the two it depends on the seed). So 20 cords need ~190-200 kg: the
  panel's "11 kg" was per cord and did not say so. Every choice now says whether it holds, and
  "kopacak kadar ince" picks a bundle that breaks at the chosen weight.

`tools/bungee_scene.ts`, 60 Hz (the demo's step):

| Jumper / cords | Peak load | |
|---|---|---|
| 45 kg / 50 | 3.8 g | holds |
| 75 kg / 50 | 3.7 g, strain 125 % | holds |
| 180 kg / 120 | 3.8 g, strain 130 % | holds |
| 90 kg / 10, 135 / 15, 180 / 20 | 11.4 - 12.0 g | holds |
| 105 kg / 10, 150 / 15, 200 / 20 | 11.2 - 11.5 g | breaks |

**Still not compared with a measured jump.** No height or acceleration record of a real jump was
found (2026-12-22). Published figures for all-rubber cords are ~200 % stretch and ~3 times the body
weight (Kockelman & Hubbard 2004, abstract); this sheathed cord is stiffer: 125 % and 3.7.

Drawing at 1024x768 on the RTX 4060 Ti: 4.0 ms (median, CPU and GPU). The browser pane itself ran at
30 frames per second in every scene, so 60 on screen was not measured.

Scene: `demo/bungee/`, loaded when first picked (about 13 MB). Models and light: `art/bungee/`.

### Open items

1. **Shock cord past ~140 % strain (known gap).** The force is not the same along the rope while
   the sheath locks, clamp and section loads disagree after that and the break load is
   30-100 % above Robline; usable below that (sections "Shock cord closed with a known gap"
   and "Training data"). 2026-12-21: the reference is converged to 175 % at 4 iterations, the
   dataset stops at 140 %; the break at 8 and 16 iterations is a failure at the test's
   termination ("Shock cord past sheath lock, iterations with float64").
2. Steel bend curve: too strong at D/d 1, dip at D/d 4 (5-seed sweep above). Needs 1x7
   strand data at small D/d, or a study of the wrap-to-lay ratio.
3. Polyester core/cover load split (~80/20 in the model) not validated; it decides what a
   cover cut costs.
4. Runs are not fully reproducible (float atomics), less so since float64 positions; the
   regression set (tolerances, three-seed means) runs before a physics change is accepted.
5. Longer specimen for nylon at D/d 8; longer steel specimen for the broken-wire
   recovery length.
6. The demo chain uses the learned axial law plus a zero-tension bending stiffness ("Learned
   bending stiffness in the chain"). The axial law's bend and contact inputs stay zero on bars
   by choice ("The axial law on a bar stays the straight one": the network's pin response is
   2-10x off where the data's is within ~10 %); a network trained on wrap-averaged inputs (what
   a chain segment sees) would be needed to use them. Twist is not carried. Breaks over bars
   use the reference bend sweep ("Breaks over a bar"); the utilisation network needs the
   strand's twist on a pin before it can replace it for steel.
7. Two pins: steel capstan ratio 5-9 % low per 90 deg; no measured two-pin strength to check
   against; effect of the specimen length on U against S not tested.
8. Steel strand flattening on pins at D/d < 8: the core wire reaches the pin through the outer
   ring. Check against strand flattening data; the model input works around it ("Steel strain
   on pins").
9. Shock cord on pins: the rubber core keeps a local strain of 1.0-1.2 on the pin while the
   legs unload (slide 1: core 1.2 at gauge 0.59; slide 2: 1.0 at 0.12, then a numerical release
   to strain 6 at 3 % of the break load). Friction on the pin alone (mu 0.13, 111 deg) cannot
   hold that ratio, so the core is locked inside the sheath there. Check whether this is
   physical; features.py stops shock cord records at the first fiber break (STOP_AT_BREAK).
10. Polyester after a bend: straight legs stretch 1.3-1.6 x more than a straight pull at low
    tension; the context has no measure of this settling, so pin cases stay at 4-6 %.
11. Shock cord bending moment: few held bends (one held-out case, 65 % of a tiny scale). The
    network's zero-tension stiffness is 100x below the held free-bend rows (5e-7 against
    5.5e-5 N m^2), so the demo takes the rows' median ("Learned bending stiffness in the chain").
    More held free bends (at several curvatures, zero and small tension) and a retrain would
    put it back in the network.
12. Polyester energy loss: fixed ("Polyester energy loss", a first catch loses 47 %). Open:
    the set is fitted to one source (Feng et al. 2024); the bedded-in loop (slip 10 %) and the
    first-cycle loss have no polyester measurement. Steel and shock cord have near-break
    cycles since v13; nylon's axhi net lost its small-strain set ("Near-break cycles ... v13
    frozen"). Nylon: fixed in v14 ("Nylon keeps its set up to the break").
13. Learned branch levels: the training loss now carries continuity at reversals and loop
    dissipation ("Branch conditions in training"); the gaps fell 2-5x, but steel loops are still
    inverted in about half of the samples (by 0.75 % of mbl), so the demo keeps its anchoring.
    The data's partial loops look energy-creating because the set grows during a loop: a creep /
    ratcheting state in the history inputs would let the model fit them instead of being held to
    a constraint. Small loops are now narrow (nylon 0.9 %, polyester and steel < 0.2 % of the
    reload work); a heavy block's sway is damped by the solver's damping, not by the material.
14. Bend loss against the wrap angle: the chain scales the 180 deg loss linearly with the wrap.
    A fibre-level sweep at 30 / 60 / 90 deg wraps would settle it; free sharp bends (at a weight
    hook, a knot, the hand) carry no loss yet.
15. Bars: capstan friction now holds and slides as e^(mu theta) ("Capstan friction on bars"),
    ~1.5 % strong. Open: the friction comes from the rope tension only (a slack rope lying over a
    bar has none from its own weight); a node arriving on a bar faster than 1 mm/s starts sliding
    (a rope whipped onto a bar does not catch on the first substep); a sharp edge (radius near
    zero) is untested; measured mu of rope on steel and wood for the demo bars.
16. Buckled segments: a slack rope lying on the ground keeps segments shortened by up to 50 %
    (the shock cord after a recoil: 3 % of its length hidden this way, ~0.1 s 180 deg folds
    while it recoils). A segment's chord cannot show a sub-segment curl; finer segments where the
    rope is slack would. The 180 deg fold at one node is stopped since 2026-12-19
    ("No hairpin at one node"); segments of a slack rope still buckle for a moment (-44 % in the
    lift test at 3 s).
17. Settled blocks that keep swinging: fixed for nylon ("The rate factor kept nylon blocks
    swinging"). Open: polyester 100 / 225 kg keeps +-0.06-0.08 kN (a few mm) and nylon 100 kg
    +-0.05 kN without decay; the material's small loops are narrow (item 13) and the solver's
    damping is all that takes it out. A small-loop loss (bedded-in ropes lose a few % a cycle)
    would settle them.
18. Steel coils pulled fast: closed 2026-12-23 ("A slack rope going taut"); the spikes and breaks came from
    segments left long without tension. Part of the 2-5 kN snatch peaks is the mass scaling (~2.5x the
    wave force v sqrt(EA rho)). Open: a held weight block with the rope under it (above).

## Phase 2-pilot: first learned rope material, end to end (2026-12-13)

A throw-away prototype to test the chain fiber sim -> rope-level data -> training -> browser
before the real dataset. Axial behaviour only: no bending, obstacle contact, rate effects or
damage; samples after the first broken fiber are dropped.

**Data** (`ml/scripts/pilot_data.py`, `ml/rope_sim/homogenize.py`). Each run cycles a 15 cm
specimen in load control between random upper / lower loads (1-4 levels, sometimes repeated),
then pulls it to failure; run 0 of each rope is a plain tensile test. A slab probe cuts the
gauge into slabs ~4 rope diameters long (6 for nylon, 4 for the shock cord): slab strain from
the mean axial displacement of the particles near each cut plane, slab force from the axial
components of the fiber tensions crossing it. Check on nylon (`pilot_data.py validate`): the
cut forces match the clamp force within 1-3 % on average (std 2-13 %, highest in the slabs next
to the clamps; contact forces across a plane are not counted); slab strains scatter around the
clamp strain (e.g. 27-34 % at the peak, clamp 30 %), the local variation that the weakest-link
behaviour comes from. Run time: 10-20 s per run for nylon, polyester and steel, 2-4 min for the
shock cord (~8 k segments, pulled to ~240 %), with the GPU at ~95 % (~55 W, < 52 C).

**Model** (`ml/scripts/pilot_train.py`). One MLP for all four ropes (3 x 64, SiLU). Inputs,
dimensionless: strain, largest strain so far, strain at the last load reversal (all / the
family's strain scale), load direction, one-hot family, and a rate slot fixed at 0 (keeps the
input layout for the rate-dependent data). Output: force / reference break load. Loss: squared
relative error with a floor (3 % of the break load, 1 % for the shock cord), every batch drawn
equally from the four families, plus a penalty on negative dF/d(strain) at the samples and at
random strains. Run 5 of each rope is held out.
- A hard-monotone network (positive weights, tanh) fitted badly (20-50 % error); the plain MLP
  with the penalty fits and comes out monotone on the test grid.
- With the relative error at a 0.3 % floor the shock cord's tiny rubber-region forces dominated
  and the cover lock-up was missed entirely; the larger floor and 20 k steps fixed it.

**Data size:** 16 runs each for nylon, polyester and steel, 6 for the shock cord: 54 runs,
3.3 MB, ~100 k slab samples; ~25 min of GPU time, most of it the shock cord. Training: 20 k
steps, ~2.5 min on the 4060 Ti.

**Fit** (held-out run 5, rms error as % of the rope's own force range, 32-wide network;
[pilot_fit.png](pilot_fit.png)):

| rope | test | train | notes |
| --- | --- | --- | --- |
| 6 mm nylon | 0.8 % | 1.0 % | bedding loop and the stiffening curve |
| 8 mm polyester | 1.4 % | 0.8 % | |
| 5 mm steel | 2.9 % | 2.7 % | the yield knee comes out rounded: up to ~8 % of MBL near 0.6-0.7 % strain |
| 8 mm shock cord | 4.9 % | 2.6 % | the test run broke a fiber at ~170 %, so the cover lock-up was only seen in training runs |

64 wide gave 0.8 / 1.2 / 2.9 / 4.6 %: no gain for 3.6x the size (55 kB vs 197 kB).
Monotone in strain on the whole test grid (no decreasing step).

**In the browser** (`demo/rope/learned.ts`; "learned (trial)" entries in the rope menu,
next to the classic laws). 80-segment rope, 2 m, weight ramped on over 2 s, averages over the
last second:
- Tension = weight within 1 % for all four ropes; no early breaks.
- Nylon 100 / 300 / 30 kg: elongation 6.4 / 15.5 / 9.6 % (classic law 7.0 / 14.7 / 9.0 %), set
  8.8 % (classic 8.4 %). Steel 800 / 1800 / 200 kg: 0.26 / 0.61 / 0.07 % (classic 0.26 / 0.59 /
  0.07 %). Polyester 300 / 600 kg: 4.75 / 8.6 % (classic 4.7 / 9.0 %); the learned rope keeps
  almost no set (fiber sim), the classic law assumed 30 % of the peak strain.
- **Gap, shock cord:** 29 N gives 40 % instead of ~55 % (the classic law and the first loading
  of the learned one agree: 26-27 N at 50 %). A swinging weight makes the rubber-region strain
  go up and down, and the pilot cycles of the shock cord all ran in the lock-up region (upper
  loads 0.5-30 % of 3.2 kN): the reloading branch at low strain was never in the data. The
  real dataset must cover load reversals at every level, for every rope.
- **Cost:** one network call is ~5 us in plain JS, ~100x the classic formula. Called naively
  (every solver iteration, 25 calls per new peak strain for the set, 8 per bisection) a frame
  took 556 ms. Next: one call per taut segment and substep (secant stiffness for the next
  substep and the force check in one), the set strain tabulated per rope at start-up: 6-16
  ms per frame. Then event-driven evaluation (below): ~1 ms, like the classic law.
- Instant weight changes (300 -> 600 kg in one frame) snap polyester and steel with both
  laws: the dynamic overshoot of a suddenly applied load is about twice the static force.

**Event-driven evaluation (same day).** The network now runs only when a segment's loading
history changes and fills small tables that every substep interpolates (`learned.ts`): one
49-point first-loading table per rope and reversal strain (quantized to 1/64 of the strain
scale, shared by all segments), one 17-point unloading / reloading table per segment, rebuilt
when its maximum strain, reversal strain or direction changes. First attempt: worse (8807
calls per frame), because raw segment strains jitter by more than the reversal dead band and
every jitter rebuilt a table. Reversals are now detected on a ~10 ms low-pass filtered strain
with a dead band of 0.5 % of the strain scale. 80-segment rope, 60 fps, 3 iterations x 24
substeps:

| | classic law | learned, direct | learned, event-driven |
| --- | --- | --- | --- |
| nylon, ramped 100 / 300 / 30 kg | 0.64 ms, 0 calls | 6.2 ms, 1920 calls | 0.78 ms, 81 calls |
| polyester 300 / 600 / 50 kg | | 6.0 ms, 1869 | 1.8 ms, 430 |
| steel 800 / 1800 / 200 kg | | 6.2 ms, 1920 | 1.3 ms, 260 |
| shock cord 3 / 5 / 1 kg | 0.76 ms | 6.1 ms, 1920 | 0.65 ms, 24 |
| nylon, 200 kg dropped at once | 0.70 ms | 6.3 ms | 0.81 ms, 79 |
| steel, 800 kg dropped at once | 0.59 ms | 6.3 ms | 1.5 ms, 334 |

(ms per frame and network calls per frame; worst single frames 5-12 ms, when many segments
reverse together.) Results match direct evaluation within 0.5 %: e.g. nylon 6.51 / 15.28 /
9.44 % elongation and 8.65 % set (direct 6.51 / 15.28 / 9.43 / 8.64 %); drop peaks 4460 vs
4461 N (nylon, 2.27 x static) and 15070 vs 15071 N (steel, 1.92 x static). The HUD now warns
when a segment passes the largest strain seen in training and shows each pilot rope's known
gap. Roadmap decision 7 makes the scheme the default for the real model.

**Lessons for the real dataset:** (1) cover load reversals over the whole range for each rope,
including the low-force region of the shock cord; (2) more steel runs near yield or a strain
scale that resolves the knee; (3) keep the one-hot family input, it costs nothing; (4) the
slab probe works and can be reused for bending (curvature from the cut-plane rotations) and
for obstacle contact; (5) evaluation count matters more than network width.

## Phase 1h: energy loss from internal dissipation; shock cord refit (2026-12-13)

**The loop-area loss was wrong, not the nylon.** The solver now sums the dissipated work
from its internal variables every substep (`RopeSim.dissip_total`, J): plastic set (branch
force x rest-length shift), the hysteresis slider (same), and fiber-fiber friction (Coulomb
force x slip left after the correction; an estimate, Jacobi averaging ignored).
`cycle_metrics` reports it as `loss_int` next to the loop-area `loss`;
`ml/scripts/loss_check.py` compares the two (cycle 0 is bedding-in, steady = cycles 2+):

| case | loop area, steady | internal, steady | internal split: plastic / slider / friction |
| --- | --- | --- | --- |
| 6 mm nylon, 1g fit, seed 0 | 1.5 +- 3 % | 13.7 +- 0.4 % | 0.5 / 9.0 / 4.2 % |
| same, seed 1 | 4.7 +- 3 % | 14.8 +- 1.0 % | 1.6 / 8.9 / 4.0 % |
| same, seed 0, pulled 4x slower | 10.4 +- 1.8 % | 15.9 +- 0.4 % | 0.6 / 8.0 / 7.3 % |
| nylon, phase 1f fit and 20 mm lay | 2.3 +- 3 % | 21.5 +- 2 % | 2.7 / 9.8 / 8.4 % |
| 8 mm shock cord (1f fit), cycle 2 | 6.7 % | 6.3 % | 0 / 5.4 / 0.9 % |

- The two agree where the loop is trustworthy (nylon cycle 0: 60 / 57 %; shock cord cycle 2).
  On the narrow, stiff nylon loops the loop area is biased low and noisy; pulling 4x slower
  moves it from 1.5 % to 10 %: the error comes from the mass-scaled dynamics (the specimen's
  scaled inertia and the velocity shift at each reversal exchange energy that never passes
  the clamp force). On the shock cord the loop area reads too high instead (cycles 0-1).
- So the 1g nylon was fine all along: **~14-16 % loss per bedded cycle**, inside the 6-20 %
  band. No refit; the retune attempt below was solving a measurement problem.
- The friction part is only an estimate: it grew from 4 % to 7 % when pulling slower, so
  the nylon loss is somewhere in ~10-16 % (loop area at low speed to internal sum).
- **Shock cord refit:** the 1f rubber fit dissipated only ~6.5 % per cycle (it had been tuned
  on the inflated loop area of the first cycles). Slider 15 % -> 35 % of the stiffness,
  E 1.85 -> 2.25 MPa: loss 17 / 13 / 14 % over three cycles to ~100 % (target ~15 %), load
  at 100 % 35 / 54 / 88 N for 6 / 8 / 10 mm (Marlow 27-40 / 48-70 / 80-120 N), break loads
  2.1 / 3.3 / 5.4 kN as before ([shockcord_check.md](shockcord_check.md)).
- Measure losses from `loss_int` from now on; the loop area stays in the tables for reference.
- Same parameters, rerun: nylon break 8.30 kN (8.60 kN before): GPU run-to-run scatter (~3 %).

### Retune attempt (before the measurement fix), reverted

Goal: bring the bedded loop loss of the 1g nylon fit (~0) back into the weak 6-20 % band
without losing the other targets, in at most two tuning rounds (6 candidates, 4 bedding
cycles each, `tune_hysteresis.py`).

| candidate (slider strain / fraction, yarn break strain) | break kN | e@50 % | Krd | residual % | loss |
| --- | --- | --- | --- | --- | --- |
| 1g fit: 0.4 % / 0.20, 0.23 | 8.55 | 18.3 | 4.70 | 5.61 | ~0 |
| 0.2 % / 0.20, 0.23 | 8.39 | 18.3 | 4.58 | 5.46 | -3 % |
| 0.2 % / 0.30, 0.23 | 6.58 | 18.0 | 5.29 | 5.17 | 13 % |
| 0.1 % / 0.25, 0.23 | 7.49 | 18.2 | 4.90 | 5.61 | 8 % |
| 0.1 % / 0.25, 0.245 | 8.06 | 19.4 | 4.58 | 5.82 | 7 % |
| 0.1 % / 0.25, 0.25 | 8.55 | 19.7 | 4.16 | 6.09 | 1 % |
| 0.1 % / 0.25, 0.24, tangent 0.47 | 8.50 | 19.1 | 4.18 | 5.55 | -6 % |

The full rerun of the best candidate (0.1 % / 0.25, 0.245) gave a 10-cycle loss of
-17 ... +1 % (negative loss is impossible: the measurement is noise) and the lay x0.75 run
failed (peak 1.2 kN instead of ~7.9 kN). So it was **reverted to the 1g fit**.

Finding: the loss read from the force-displacement loop scatters by about +-10 % between
nearly identical runs and cycles (force noise ~+-25 N on a 1.6 kN loop of only ~4 % strain),
larger than the target band itself. It cannot be tuned this way, hence the internal
dissipation measure above.

## Phase 1g: nylon recalibrated with the measured lay; interactive preview (2026-12-13)

**Nylon lay.** The 6 mm 3-strand nylon rope lay moved from 20 mm (3.3 D, assumed) to
26.4 mm (4.4 D, measured on 4 and 8 mm nylon by Halabi et al. 2023, another maker). The strand
(yarn) lay of 12 mm is still assumed. The longer lay stiffens the rope, so the effective yarn
was refitted (`ml/scripts/tune_hysteresis.py`, 11 candidates): E 5.0 -> 3.7 GPa, post-yield
tangent 0.32 -> 0.45 E, break strain 0.27 -> 0.23. The old fit is kept as `NYLON_LAY33`.

| | target | lay 20 mm (old) | lay 26.4 mm (new) |
| --- | --- | --- | --- |
| break load | 8.34 kN (Marlow) | 8.11 kN | 8.60 kN (+3 %) |
| elongation at 50 % of break | ~20 % | 21.9 % | 18.3 % |
| bedded Krd (Weller, 20 % MBL) | ~4.9 | 5.2 | 4.6-4.9 |
| bedded strain range | ~4.0 % | 3.7-4.4 % | 4.3 % |
| residual strain after 10 cycles | 5.8 % (after 11 h rest) | 8.4 % | 6.0 % |
| bedded loop loss | 6-20 % (weak source) | 10 +- 6 % | ~0 +- 5 % |

Better on every measured target except the loop loss, which is now below the (weak) target
band: **open item** (raise slip_fraction and refit, or find better loss data). Lay
sensitivity now spans 26.4 mm x0.75 / x1 / x1.25: bedded Krd 4.6 / 4.9 / 5.5, break load
7.92 / 8.35 / 8.57 kN ([lay_sensitivity.md](lay_sensitivity.md)).

**Interactive preview** (`demo/interactive.ts`, `demo/rope/`): the default page now is a rope
you can grab, drag and throw, with gravity, ground and bar contact with Coulomb friction, hanging
weights (ramped in over ~2 s) and weakest-link breaking; four scenarios (hanging weight, two
posts, over a bar to a ground anchor, free on the ground) and the four calibrated products.
Classic physics, CPU, ~0.7 ms per frame:
- Rope-level tension laws fitted to the calibrated products (first loading), plus a straight
  unloading line to a permanent set (nylon 0.55 x max strain, polyester 0.3 assumed, steel
  elastic unloading, shock cord 0.1). Nylon loaded with 200 kg and unloaded keeps 6.2 % (Weller
  5.8 %).
- XPBD on a chain of 81 nodes, all segment constraints solved together each iteration
  (tridiagonal, Thomas algorithm), with an active-set loop for "ropes cannot push".
- Weibull segment strengths scaled so the expected weakest link is the datasheet break load.
  A segment breaks after its strength is exceeded for 3 substeps (~2 ms), which filters the
  single-substep spikes of the snap-back after a break.
- Checks run in the page: hanging 200 kg, tension within 1 % of the weight and elongation on
  the material law for all four ropes; two posts with 225-1500 kg, tension within 2 % of the
  statics; breaks always at the weakest segment at its strength (steel 20-22 kN, nylon
  7.1-8.4 kN); a sudden 100 kg load peaks at 2.4x static.
- Lessons, also for the WebGPU solver later: (1) start the active set with nearly taut
  segments, else the correction creeps one segment per iteration and a falling rope
  over-stretches; (2) taut chains of light nodes zig-zag sideways once T > m_node L0 / h^2
  (the transverse wave crosses more than a segment per substep), fixed by tension-dependent
  inertia scaling with gravity on the real mass; (3) a fixed Kelvin-Voigt time constant
  over-damps segment-scale modes and makes the rope creep, so it is capped per segment at
  critical damping and slow modes get a light velocity drag instead.
- Not real yet: bending stiffness, rope-rope contact, rate effects, the bending strength loss
  over the bar (phase 2a).
- Fix after user report "the steel rope breaks over the bar, the weaker ones do not":
  (4) tension is now the solver's force (-lambda / h^2), not the material law at the segment
  length: the positions keep a small nonlinear residual that a stiff rope reads as kN (0.1 mm
  on a 37 mm steel segment is 8 kN); a whipping steel rope showed 2.2 kN phantom peaks, now
  13 N. (5) The tension-dependent inertia followed the tension within each oscillation and
  pumped energy into a stiff rope (heavy when taut, light when slack): the weight was thrown
  up and caught, which is a real shock load and snapped the steel. The scaled inertia now
  rises at once with the momentum kept and relaxes over 0.5 s. (6) The bar scenario anchors
  the rope to a 2 m post instead of the ground, so the hanging side is the longer one and the
  rope no longer slides over the bar while the weight ramps in. Steel over the bar now holds
  50-600 kg (side tensions within ~15 % of the weight; steel rings for a while, little
  damping) and breaks only above its MBL (2500 kg).
- Dragging the end with the mouse is kinematic (an unstoppable hand): pulled beyond its
  length any rope breaks, steel included.

## Phase 1f: shock cord validation, rubber hysteresis, measured lay lengths (2026-12-13)

**Shock cord sources**
- Marlow standard shock cord datasheet, all sizes 3-10 mm (copy hosted by
  [Shelter Bay Marina](https://shelterbaymarina.com/wp-content/uploads/2025/10/standard-shockcord-poly-2024-data-sheet.pdf)):
  g/m and min/max load at 100 % elongation per diameter (8 mm: 48 g/m, 48-70 N). Parallel
  natural rubber threads, 12-24 plait polyester cover. No break load.
- [Southern Ropes shock cord](https://southernropes.co.uk/wp-content/uploads/2025/09/shockcord.pdf)
  (image-only PDF): break load 120 kg for 3-5 mm, 300 kg for 6-7 mm, 500 kg for 8-10 mm.
  Coarse classes (8 and 10 mm identical), so a weak check only.
- Fabris et al. 2012 (UBC MTRL 585 student report re-analysing D.R.H. Jones' bungee accident
  investigation): three 19 mm cords, braided sheath over many fine parallel rubber filaments,
  tested to 100 % (1324 N per cord at 100 %). Loading work 27.7 kJ, loop 7.6 kJ: **~27 % loss
  per cycle**. One used cord from an accident, much thicker than ours.
- PSU elastic hysteresis interactive (rubber band, ~5x stretch): model form only, no numbers.
- A second AI summary quoted 10-16 % (stable cycles) / 18-25 % (first cycle) for braided
  shock cord, 5-8 % for unfilled and 10-15 % for filled natural rubber at 100 %. Its sources
  could not be checked (Wiley page behind a bot check; the Sage link is a journal home page,
  not an article): **unverified**.

**Size scaling** ([shockcord_check.md](shockcord_check.md)): the 8 mm construction scaled
geometrically to 6 and 10 mm, mass per metre from the Marlow table, no refit:

| d | load at 100 %: Marlow | sim | break: Southern Ropes | sim |
| --- | --- | --- | --- | --- |
| 6 mm | 27-40 N | 39 N | 2.94 kN | 2.08 kN |
| 8 mm | 48-70 N | 56 N | 4.90 kN | 3.14 kN |
| 10 mm | 80-120 N | 96 N | 4.90 kN | 5.22 kN |

The stiffness check passes at all three sizes (only 8 mm was fitted). Break loads are the
right order of magnitude (-30 % to +7 %) against a coarse source; not fitted.

**Rubber hysteresis.** Without it the cord lost only ~2.6 % per cycle to 100 % (sheath / core
Coulomb friction). Added the Jenkins branch to RUBBER (slip_fraction 0.15, slip_strain 0.15,
E refitted 1.5 -> 1.85 MPa to keep the load at 100 %). Target ~15 % (between the unverified
10-16 % and Fabris' 27 %), **provisional**. Result: 14.5 % mean over 4 cycles in the tuning run,
13 / 12 / 7.5 % in shockcord_check (cycle-to-cycle noise ~+-4 %). Load at 100 %: 56-59 N.
Limitations: no Mullins effect (first cycle not lossier), no rate dependence, and the slider
leaves 8-17 % strain at the 2 N lower load where a real cord recovers with time.

**Measured lay lengths of 3-strand ropes** (Halabi et al. 2023, Sci Rep 13:17768,
[open access](https://www.nature.com/articles/s41598-023-44816-x), Fig. 2, measured per
ISO 2307): nylon 4 / 8 / 12 / 16 / 20 mm: pitch 18 / 35 / 40 / 50 / 60 mm (p/D 4.5 / 4.4 /
3.3 / 3.1 / 3.0); bulk polyester 20 / 30 / 40 / 50 / 55 mm; high-strength polyester 21-22 / 24 /
42 / 55 / 60 mm. So the unverified "2.8-3.5 D" only holds from 12 mm up; thin ropes are laid
longer. Our 6 mm nylon uses 20 mm (3.3 D); ~26 mm (4.4 D) is more likely (different maker),
i.e. the lay x1.25 case of the sensitivity study (bedded Krd 7.0 vs 5.5): **to recalibrate**.
The same paper: bedding-in (3-5 cycles to 20 % MBL) lowers the nylon break strain by ~10 % on
average and barely changes the break load; pull speed 250 mm/min (ISO 2307).

ISO 9554:2019 has a clause 4.2.6 "Lay length or braid pitch" (seen in the contents of the free
sample; its text is not in the sample). An AI summary says it sets no numeric limit, only a
constant lay ratio per production lot: unverified. Another AI summary says ISO 2307 beds in
with 10 cycles to 50 % MBL; Halabi (citing ISO 2307) used 3-5 cycles to 20 %: unresolved.
The ropes cannot be measured here, so the assumed lays stay, results carry the sensitivity
band, and the lay is a model input that can be set once a real value is known.

## Phase 1e: lay length sensitivity and steel validation (2026-12-13)

**Lay length sensitivity** ([lay_sensitivity.md](lay_sensitivity.md)): all lay lengths x0.75 /
x1 / x1.25. Stiffness-type results depend strongly on the lay: nylon bedded Krd 3.6 / 5.5 / 7.0,
shock cord load at 100 % 42 / 59 / 113 N, nylon elongation at 50 % load 27 / 23 / 21 %. Break
loads less so (nylon -9 % / +5 %; steel guy strand -1 % / +0.5 % after the gap fix below),
except the braid: -27 % with the shorter lay.
The fitted fiber parameters are therefore tied to the assumed lay lengths, and the lay must
be a model input with a wide range in the dataset. Run-to-run spread from non-deterministic
GPU summation is ~3 % (nylon 8.11 vs 8.34 kN with the same seed).

Lay lengths in use vs ranges quoted by an AI summary of the standards (**unverified**, to be
checked against the standard texts): guy strand 14 d (ASTM A475 <= 16 d, CSA G12 12-16 d),
PC strand 16 d (EN 10138-3 14-18 d, ASTM A416 12-16 d), 3-strand nylon 3.3 d (2.8-3.5 d),
8-plait 3.75 d (3.5-4.5 d). All inside. The earlier 3 mm steel strand used 7.7 d, far outside.

Verified from the standard text, ASTM A416/A416M-99 (seven-wire prestressing strand,
[PDF](https://www.universaltestmachine.com/uploads/ASTM%20A416%20PDF.pdf)):
- pitch 12-16 x nominal diameter (3.1.1), right or left lay;
- yield = load at 1 % extension >= 90 % of the minimum breaking strength (low-relaxation),
  85 % (stress-relieved) (6.3) -> a strand-level check for the simulator;
- total elongation >= 3.5 % on >= 600 mm gauge (6.4);
- centre wire larger than any outer wire by 0.025-0.10 mm (Table 3; 0.051 mm at 9.5 mm,
  ~1.6 % of the wire diameter);
- Table 1, e.g. grade 1860, 9.53 mm: 102.3 kN, 54.8 mm2, 432 kg/km; grade 1725, 9.5 mm:
  89.0 kN, 51.6 mm2, 405 kg/km.
Not usable: the guneycelik.com.tr EN 10138 file is the 2002 draft of Part 1 (general
requirements) and only its contents page has a text layer; the Studocu ASTM A475 page is a
paywalled preview.

**Steel validation** ([steel_check.md](steel_check.md)) against two primary datasheets:
CSA G12 1x7 guy strand (Super Metal Products: wire diameter, area, mass, minimum break load
for grades 1100/1300/1500) and Bekaert prEN 10138-3 7-wire PC strand (area, mass, min/max
break load, 0.1 % proof load, E = 195 GPa).
First run (outer wires at helix radius 2 r x 1.06): PC strand modulus 157 GPa vs 195 GPa,
guy strand 177-193 GPa, core wire first to break in 11 of 12 runs.

**Root cause: the 6 % radial gap between the outer wires and the core**
(`scripts/steel_modulus_diag.py`, 9.3 mm PC strand, 0.5 m). Under load the outer wires settle
onto the core; while they do, they stretch less than the core (outer / core strain 0.77 at
40 % of the peak instead of cos^2(lay angle) = 0.98), so the strand is soft and the straight
core is overloaded. More solver iterations (174 GPa) or a shorter specimen (153 GPa) do not
fix it; a tight geometry does:

| Variant | E 10-40 % of peak | outer / core strain |
| --- | --- | --- |
| gap 1.06 (old) | 157 GPa | 0.77 |
| gap 1.06, 4 iterations | 174 GPa | 0.78 |
| gap 1.06, 0.25 m | 153 GPa | 0.77 |
| tight (gap 1.012, neighbours just clear) | 188.5 GPa | 0.96 |
| tight, core wire +2 % | 185 GPa | 0.97 |
| analytic E (1 + 6 cos^3 a) / 7 | 195.7 GPa | 0.98 |

Real steel strand is laid tight on the core (A416 even requires a larger centre wire so the
outer wires do not touch each other), so `steel_cable()` now defaults to the tightest helix
radius at which neighbouring outer wires stay clear (`tight_strand_gap`), and the PC strand
uses a 1.6 % larger centre wire (A416 Table 3). The synthetic ropes keep GAP = 1.06: there the
gap stands in for real constructional stretch and is part of their calibration.

Also fixed: the steel secant stiffness in `lay_sensitivity.py` and the steel elongations in
`calibrate.py` skipped strains below 0.2 %, where steel carries 40-50 % of its break load
(that produced the meaningless 2686 kN "EA" in the first sensitivity table).

**After the fix** ([steel_check.md](steel_check.md), 3 seeds each):

| Case | Table | Simulation |
| --- | --- | --- |
| CSA 5 mm guy strand, grades 1100 / 1300 / 1500 | min 16.5 / 19.5 / 22.5 kN | 16.1 / 18.8 / 22.0 kN (-2 to -4 %) |
| | E ~194 GPa (analytic) | 186-196 GPa |
| Bekaert 9.3 mm Y1770S7 | Fm 92.0 (max 106) kN | 84.9 kN (-8 %) |
| | E 195 GPa | 189 GPa (-3 %) |
| | Fp0.1 / Fm 0.88 | 0.91 |
| A416 load at 1 % extension / break | >= 0.90 | 0.92-0.93 |
| Lay x0.75 / 1 / 1.25 (guy strand), EA sim / analytic | | -3.4 % / -1.4 % / +2.2 % |

- Efficiency (break load / (metallic area x grade)) is 0.91-0.93 in every case. For the guy
  strand the table implies 0.94-0.95. For the PC strand the gap is larger because prEN 10138
  and A416 define the grade on the strand area (Fm = Rm x Sn exactly: 1770 x 52 = 92.0 kN):
  the wires of a real Y1770 strand must be ~1900 MPa. Our wires use the grade as their mean
  strength, so a -8 % there is a definition gap, not a mechanics error.
- The outer wires now break first (most runs) instead of the overloaded core.
- Seed scatter of the break load < 2 %; the table min-max range (15 %) is production
  variation that the model does not have.

The steel product used by `calibrate.py` is now the 5 mm CSA guy strand, grade 1500.

## Phase 1d: hysteresis and bedding-in (2026-12-13)

Run: `cd ml && uv run python scripts/cyclic.py` (after `calibrate.py`, which provides the
simulated break load). Load-controlled cycles 0.4 -> 20 % of break load, like the bedding-in
protocol of Weller et al. 2015 (44 mm nylon 6 rope, see [literature.md](literature.md)).

![cyclic](cyclic.png)

First result with the purely elastic nylon fit: loading and unloading curves coincided, no
loop, 0.7 % residual strain and no stiffening after bedding. Interfiber friction alone gives
almost no hysteresis, so it has to come from the yarn material itself.

Nylon yarn model now (`materials.NYLON`): plastic set on first loading (yield 0.3 %, post-yield
tangent 0.32 E), E 5 GPa on unloading with strong strain stiffening, and a Jenkins
(spring + slider) branch with 20 % of the stiffness that slips beyond 0.4 % strain. Break
strain refitted to 0.27 so the break load stays at the datasheet value.

| 6 mm 3-strand nylon, 25 cm, 10 cycles | Reference | Simulation |
| --- | --- | --- |
| Break load | 8.34 kN avg (Marlow) | 8.11 kN |
| Elongation at 50 % of break load | ~20 % (Marlow) | 21.9 % |
| Strain range, first cycle | 14.7 % (Weller, parallel-strand rope) | 11.7 % |
| Strain range, bedded cycles | ~4.0 % (Weller Krd law integrated over 0.4-20 % MBL) | 3.7-4.4 % |
| Secant stiffness Krd, bedded | ~4.9 | 4.6-5.9 (mean 5.2) |
| Residual strain | 5.8 % after 10.8 h recovery at low load | 8.4 % right after cycling |
| Energy loss per bedded cycle | ~6 % (low-amplitude mooring) to 10-20 % (informal) | 10 % +- 6 % |
| Energy loss, first cycle | "well over half" in a drop test (Leuthäusser) | 69 % |

Notes: the residual strain is higher because recovery over time is not modelled; the bottom
strain creeps ~0.7 % over 10 cycles (ratcheting). Rope-level loop areas are noisy (+-6 % per
cycle) because of contact stick-slip, so the loss is averaged over cycles 2-9.

Solver changes: the clamp displacement is integrated (it can reverse); changing the clamp
speed also shifts the specimen's homogeneous stretch velocity, which removes the inertial
shock of mass-scaled specimens at reversals (and the start-up transient of tensile tests);
cycle loops pair the frame-mean force with the mid-frame strain (otherwise the loop area is
biased negative). Polyester and rubber have no hysteresis yet (no usable data for rubber).

## Phase 1c: calibration against datasheets (2026-12-12)

Full table and sources: [calibration.md](calibration.md). 25 cm specimens of four real products,
mass per metre matched to the datasheet.

| Product | Datasheet | Simulation |
| --- | --- | --- |
| 6 mm 3-strand nylon (Marlow) | 8.34 kN avg; 20 % at 50 % load | 8.11 kN (-3 %); 21.9 % (with the phase 1d hysteresis model) |
| 8 mm polyester 8-plait (Marlow) | 8.7 kN avg; 1.7 / 2.8 % at 10 / 20 %; 13 % at break | 8.92 kN (+3 %); 1.3 / 2.7 %; 13 % |
| 8 mm shock cord (Marlow) | 48-70 N at 100 % | 59 N |
| 3 mm 1x7 galvanised steel (retail listing) | 8.69 kN | 6.75 kN (-22 %) |

What was fitted (each from one datasheet; the other numbers are checks):
- Nylon rope yarn E 1.58 GPa, break strain 0.233 (raw filament kept as `NYLON_YARN`): twisted
  yarn in a rope is softer than the filament, and the rope/fiber strain ratio is ~1.37.
- Polyester rope yarn E 7 GPa, linear, break 0.135 (raw filament kept as `POLYESTER_YARN`).
- Shock cord sheath lay 8 mm so the braid locks just past 100 % extension.
- Steel is not fitted: the only source found is a retail page whose load needs a stronger
  wire grade than 35 g/m allows (~7.9 kN max at 1770 MPa). The simulated 6.75 kN is 85 % of
  the summed wire strength, normal for a 1x7 strand. To revisit with an EN 12385 table.

Solver fixes found by calibration:
- **Self-contact of a fiber with itself** was skipped only for neighbours within 3 segments.
  With segments shorter than the fiber diameter (1 mm segments, 2.1 mm rubber strands) a
  segment touched its own neighbours, which exploded on the first frame. The skip now uses the
  arc length between the segments (must exceed twice the contact diameter).
- **Selective mass scaling**: one global factor set by the stiffest fiber (polyester sheath)
  made the rubber so heavy that its wave speed fell below the pull speed; all stretch piled up
  at the clamp and the sheath broke there. Each segment is now scaled only as much as its own
  stiffness needs, and the tensile test warns when the pull speed is not well below the
  slowest wave speed.

Remaining gaps: no hysteresis, rate or creep yet; elongation is measured on a fresh rope with
a 2 % preload, not after the datasheet's bedding-in cycles; core/cover mass splits of the
braid (55/45) and shock cord (75/25) are assumptions.

## Phase 1b: physics improvements (2026-12-12)

Solver: `ml/rope_sim/solver.py`, XPBD Cosserat rods on Warp, red/black Gauss-Seidel per fiber,
capsule contact with friction, mass scaling for quasi-static tests (omega*dt = 0.5).
6 cm specimens, 3 mm clamps, ~1-1.2 mm segments.
Run: `cd ml && uv run python scripts/tensile.py` (the demo's recordings: `scripts/replay.py` since 2026-12-25)
(`ROPE_ITERS=4` for more solver iterations, `ROPE_SEED=n` for another strength draw).

![tensile](tensile.png)

| Rope | Fibers | Peak force | Strain at peak | Run time (4060 Ti) |
| --- | --- | --- | --- | --- |
| 1x7 steel strand, 0.5 mm wires | 7 | 8.06 kN | 1.5 % | 7 s |
| 3-strand nylon, 0.4 mm yarns | 21 | 1.81 kN | 17 % | 17 s |
| braided polyester sheath + core | 15 | 3.30 kN | 10 % | 16 s |
| elastic cord: 7 rubber strands + polyester braid sheath | 15 | 955 N | 120 % | 91 s |

What changed since phase 1:
- **Materials per fiber** (rubber core + polyester sheath in one rope).
- **Plasticity**: 1D return mapping with linear hardening (steel yields at 0.75 %, nylon 5 %,
  polyester 3 %); plastic strain lengthens the segment's rest length.
- **Weibull size effect**: `break_strain` is the mean for a fiber of `ref_length` (5 cm); each
  segment's scale is multiplied by (ref_length / L)^(1/m), so results do not depend on the
  segment length.
- **Poisson thinning**: contact radius r0 * (1+eps)^-nu. Rubber (nu 0.5) thins as it stretches,
  which lets the braided sheath close down on it.
- **Elastic cord sheath**: steep braid (yarn ~2.3x longer than the cord). Rubber alone carries
  the load to ~60 %, the sheath locks around 80-120 % and breaks at 955 N; the bare rubber
  core would carry ~17 N at 100 %.
- **Damping relative to the homogeneous pull**: absolute velocity damping times the scaled
  mass acted as a ~1 kN viscous brake on the slack braid (all deformation piled up at the
  pulled clamp). Damping now acts on v - v_ref, with v_ref the affine stretch velocity.
- **Iterations per substep** (`SimConfig.iterations`). 1 vs 4 iterations: curves before
  failure differ by 2-6 %, steel peak by 9 % (8.08 vs 8.82 kN); 4 iterations are 3x slower.
  Use 1 for exploration and 2-4 for the final dataset.

Checks:
- Steel: 8.06 kN = 83 % of the summed wire strength (7 x 0.785 mm^2 x ~1.77 GPa = 9.7 kN).
- Steel loaded slope ~8.9e5 N vs analytic ~9.9e5 N (EA * cos^3 of the 16 deg lay angle).
- 3-strand nylon loaded slope ~1.46e4 N vs ~1.5e4 N analytic (two ~24 deg lay angles).
- Break locations: 14-29 % of first breaks fall within 10 % of a clamp (uniform would be 20 %),
  so no strong grip effect. With the same seed all ropes draw the same strength sequence;
  the dataset must vary the seed.

The table above is from before calibration (phase 1c changed NYLON, POLYESTER, RUBBER and the
mass scaling); `docs/tensile.png` and the web demo are regenerated with the new values.

Known limits:
- No creep / rate dependence, no temperature or wet strength loss.
- Broken pieces keep rubbing (pull-out friction), so force stays at a few % of peak.
- Mass scaling makes these runs quasi-static only. Dynamic scenarios need real masses.

## Close-up and slow motion at a break (2026-12-22)

`demo/closeup.ts`, used by the rope scenes and the bungee. A second camera draws the segment nearest
to breaking (largest tension / (strength x bend factor), `weakest()` in `demo/rope/chain.ts`) into a
canvas in the top right corner, with that ratio as a bar. The camera is fixed to the rope's own frame
(position without any lag, turning with the rope; only levelling and the change to another segment
are gradual), so the rope stands still in the picture: 0.0 px of motion before a break. After a break
it is fixed to the torn end on the rope's fixed side. Both the close-up and the slow motion can be switched off.

- **Slow motion is simulated, not replayed.** The physics step gets finer with the speed (24
  substeps per frame as before). Rope scenes: x8 from 96.5 % of the local strength (55 % in the
  drop and tow scenes, where the snatch passes the rest in a few ms), x60 from 99.3 % and for 0.7 s
  on the screen after the break, then x24. The drop scenes are x4 already and stay at x24 on top.
  At most 4 s of waiting near a break, so a rope that hangs just below it does not stay slow.
- **Bungee.** The worker runs seconds ahead, so the break is known before it is shown: x16 from
  0.08 s before it. The worker's steps are 16 times finer there; frames now carry their own times
  and the playback interpolates between uneven ones.
- **Same results with it on and off** (GPU, default weights; each run has its own strength draw):
  drop peaks nylon 5.90 / 5.90, polyester 8.49 / 8.69, steel 24.6 / 24.3 kN; tow nylon 4.99 / 5.11,
  polyester 6.88 / 6.80, steel 23.5 / 23.5 kN. In tow the steel rope held in one run and broke in the
  other: its peak is at its break load, so the draw decides.
  Bungee: held 180 kg / 20 cords and 90 / 10, broke 200 / 20, 180 / 17 and 120 / 10, as before.
- **Picture only:** the torn strands (count, length, opening) are drawn, not simulated; the chain has
  no strands. Each torn end is drawn half a segment past its last node, so the ends meet at the
  moment of the break. The rope is drawn at 2x its radius in the close-up too.

## Bungee: contact with the bridge (2026-12-22)

The cord went through the arch and the platform: the bungee's chain had no solids. (The learned model
is the material: stretch, loss, break. Contact is the solver's.) `demo/rope/solids.ts` now keeps the
cord and the jumper's body out of the bridge.

- **Shapes:** 304 box beams within 16 m of the platform, written by the bridge's own Blender script
  (`bridge.py -- solids` -> `demo/rope/bridgeSolids.json`), so they match what is drawn. Left out:
  paint, web stiffeners, railing bars under 3 cm.
- **Whole segments, not nodes:** a stretched cord's nodes are up to half a metre apart and the braces
  12 cm thick. The deepest point of a segment is moved out along the box's normal, with Coulomb
  friction (0.3, an estimate). The radius is the bundle's, thinner when stretched.
- **Checked** (16-24 s of a jump, seven weight / bundle pairs): the cord's centre line is inside a
  beam in 0 frames while the cord holds; before, in 125 of 1321, up to 21 cm deep. (After a break the
  end recoils at up to 240 m/s: 2 of 841 frames, 2.5 cm.) Peaks and turning heights are as
  before (75 kg: 3.69 g; 33.5 m), 60 and 240 Hz agree, 180 kg / 20 cords holds and 200 / 20 breaks.
- The contact does not move the last node: a brush of the last piece with the platform's edge at
  take-off threw a 45 kg jumper with 17 g. The body has its own contacts, from 0.6 s after the leap.
- Not in it: strength lost where the cord bends over a steel edge, abrasion, the canyon's walls.

## Bungee: long lens and selfie stick (2026-12-22)

Two views in place of the free camera (`moveCamera` in `demo/bungee/scene.ts`):

- **Tele:** a fixed long lens over the canyon, higher than the bridge, ahead of the leap and to one
  side. It only turns and zooms.
- **Selfie:** a camera on a 0.92 m stick in the right hand. The arm is part of the simulated body: it
  reaches ahead with limited muscle torque and stays tensed (`STICK` in `ragdoll.ts`), so the cord's
  catch throws it over the head as it would a real arm. Damped like the other limbs it swung twice
  afterwards; it has its own damping, about 0.6 of critical. Strength and damping are estimates and the
  stick weighs nothing. The fist is a second morph target of the gloves (`addGrip` in `body.ts`).
- The stick is there from the start of a jump or not at all: choosing the view starts a new jump.
  Without it the jump is the same as before, bit for bit; with it the peak load and the lowest point
  differ by at most 0.02 g and 0.13 m (75, 115 and 180 kg).
- The selfie picture is steadied against the breast, not the world; against the world the jumper left
  the picture for half a second at the catch. Its upright leans back 45 degrees, since the camera can
  look straight down the breast's own upright.
- **Seen on the way, not changed:** the jumper turns about the cord at 200-400 degrees/s after the first
  catch, with or without the stick. Nothing in the model resists that twist (the ring turns freely). Not
  checked against a real jump.

## The demo's interface (2026-12-22)

- **Two places** (`demo/nav.ts`): the bungee jump is the demo and what the page opens on; the test
  scenes and the fibre-level viewer are the rope laboratory. The place is the URL hash (`#drop`, ...).
- **Laboratory's scene picker** (`sceneMenu` in `demo/ui.ts`): a drop-down menu above the panel, with
  arrow keys and Escape. It replaced labels hung on a simulated rope across the bottom of the screen,
  which drew the eye away from the scene. Names, pictograms and one-line descriptions: `demo/labels.ts`.
- **Panel:** the ropes as swatches of their own patterns, learned / classic as a switch, a load bar per
  rope (load over breaking strength, with a tick at the peak), explanations folded away. The old
  `<select>` elements are still the state; the buttons mirror them, so scripts work as before.
- The laboratory opens on the four ropes side by side, with the learned model.
- **Rope on a bar, pole or the ground** (`layOn` in `demo/rope/ropeMesh.ts`; the picture only): a segment
  wrapped round a bar is an arc in the solver, but it was drawn as the chord between its nodes, and thin
  ropes are drawn at twice their thickness. On the 10 cm pole the nylon rope sank 3.8 mm into the wood
  (219 of 807 surface points near it). It is now drawn on the same tangent-arc-tangent path at the drawn
  radius: 0 points inside, on the pole and on the 6, 2 and 1 cm bars, all four ropes. Turns no
  longer pass through each other either ("The rope no longer passes through itself").
- The pole scene's camera backs off until the stake, the free end and the pole are in the free part of
  the picture (`fitView`), whatever the window's shape.
- The pole scene's rope starts as a flat coil beside the pole, its free end marked. The ropes are straight
  at rest (no coil set in the bending law), so a loose coil springs open: steel moved 2.5 m in 5 s. The
  coil is therefore pinned, as if tied, and let go when the rope is first taken; steel then springs open
  in the hand. Letting it go bit by bit instead jerked the rope (1.7 kN nylon, 10 kN steel).
- When the graphics device is lost the page says so. Seen once (2026-12-22, a driver reset while a lab
  scene was loading); five loads of the same scene afterwards were fine. Cause not found.
- The picture is shifted (camera view offset) clear of the panel.
- **Start of the page:** the learned laws' set-strain tables are made entry by entry when needed (and
  in idle moments) instead of all at once: about 3 s from page load to the first jump on the
  development machine, 12 s before. Same values, bit for bit.
- **Speed readout** (`demo/perf.ts`, in the header): pictures per second, solver steps (substeps) per
  second, where the rope is computed, and on the CPU the time of one chain step (24 substeps). The
  bungee worker's time includes the jumper's body, and it runs ahead, so a step over 16.7 ms while the
  cord tightens (19 ms seen) costs no picture. The GPU's own time is not measured.


## The laboratory's workshop (2026-12-23)

The test scenes stood in the dark with boxes for props. They now share one workshop, generated in Blender
(`art/workshop/`, `demo/workshop.ts`): brick wall, bench, rope drums, pallet rack, a measuring board with a
10 cm grid and heights in metres behind the ropes; a gantry with beam clamps, guyed posts, a bar stand, a
bollard and ring bolt, cast weights with their mass on them, a tow tractor with turning wheels.

- **The picture only.** No solver file changed; the props are fitted to the contact shapes the solver has
  (cube, cylinder, ground). The gantry's legs, the posts and the tractor are not obstacles for a rope.
- **Light:** the room's is path-traced and baked, the props' is real time. White nylon first read as grey:
  the lamp gave the props about half the light the room was baked with, and the grooves in the nylon
  texture were too dark. The props now get somewhat more light than the room, and board and floor mat are
  dark, so that white, steel, navy and black ropes all stand out.
- **Cost:** 0.7 ms per picture at 1920 x 1080 and 2.2 ms at 2940 x 1660 on the RTX 4060 Ti (four-rope
  scene, without the close-up). 6.7 MB, loaded with the first laboratory scene, not with the bungee jump;
  the workshop is up 4.3 s after opening a laboratory scene directly.
- The camera is kept inside the room (`keepInside`).
- Peaks in the drop scene as before (nylon 5.9 kN held; polyester 7.7 and steel 21.9 kN broke).

## Slow pull to drop: the first check against measured drops (2026-12-23)

Question: calibrated on a slow pull, as our ropes are, does the simulation predict a drop? Tested on
ropes that have both (PMI, ITRS 2001; docs/literature.md, "Measured drop tables"). One mass on a massless
rope with a knot at each end, all on their measured slow-pull curves, nothing fitted:
`python3 tools/pmi_drops.py`. It tests the assumption the demo rests on, not our nets or our four ropes.

| Mean of prediction / measured | drops | peak, slow curve | with nylon rate factor | stretch, slow curve | with rate factor |
|---|---|---|---|---|---|
| All | 39 | 1.14 | 1.17 | 1.30 | 1.17 |
| Fall factor 0.25 | 14 | 1.15 | 1.17 | 1.34 | 1.19 |
| 0.5 | 12 | 1.11 | 1.14 | 1.29 | 1.17 |
| 1.0 | 11 | 1.19 | 1.22 | 1.23 | 1.13 |
| 2.0 | 2 | 1.06 | 1.13 | 1.37 | 1.26 |

- **Expect the demo's drop peaks of fibre ropes to be about 15-20 % high.** The order of the ropes and
  the change with fall height come out right. Says nothing about steel wire rope.
- **Rate forms tried, one constant each:** factor by the logarithm of the momentary rate (best 0.20 per
  decade: stretch 1.01, peak still 1.10), factor linear in the rate (0.2 s: peak 1.01, stretch 1.19), a
  viscous force (0.02 of the curve's top load per 1/s: 1.04, 1.23). None gets both. A part of the energy may also go into the rig, which
  the report puts at "no appreciable drag". (Two-constant forms do get both, and the rate factor is gone: next section.) **The rate factor stays as it is**: the data do not single out
  another form, there is no force-time curve or rebound in them, and the momentary-rate form was dropped
  before for its effect on the loss.
- Assumed: a knot stretches 10 % up to 176 lbf, where the report's knot curves start (0 to 25 % moves the
  mean peak by 1 %); the fall is counted from the rest position with the weight on.
- Beyond a curve's last point it is continued on its last slope (marked in the output).
- **Nine-drop test, stiffness question answered:** mostly knots (docs/literature.md, "Nine drops",
  `tools/knot_drop.py`). It also means that test does not say which law is better, the learned or the
  classic one. A test that could: repeated drops or load cycles on spliced or clamped rope.

## Nylon takes up more in its first fast loading (2026-12-23)

Measured drops of nylon ropes show a lower peak **and** a smaller stretch than their slow-pull curve predicts: the rope
takes up more energy than the slow curve holds. Our rate factor (stiffer by up to 24 %) got the stretch
a little better and the peak worse. `tools/pmi_rate_forms.py` fits two-constant forms to peak and stretch of the 39
PMI drops and judges each on the rope left out:

| form (S: slow curve, r: strain rate) | peak, stretch / measured, left-out rope | rms % |
|---|---|---|
| slow curve | 1.14, 1.29 | 15, 28 |
| S (1 + 0.2 log10 r) | 1.10, 1.01 | 11, 12 |
| S (1 + 0.63 r^0.5) | 0.99, 1.00 | 7, 11 |
| **S + a relaxing part (1.05 dS, 46 ms)** | **1.00, 1.03** | **7, 11** |
| relaxing part from the strain, not from S | 0.98, 1.04 | 8, 12 |
| 1.15 S + constant friction | 1.02, 1.01 | 9, 13 |

Those ropes have knots, which could be the cause. So the forms went unchanged onto ropes with spliced eyes
(`tools/lanyard_rate_forms.py`; the slow curves are rebuilt as power laws from the sources' own numbers):

| | measured | slow curve | old rate factor | relaxing part |
|---|---|---|---|---|
| 1976 nylon lanyards, peak / measured (four curves) | 1 | 1.20 0.99 1.16 1.18 | 1.24 1.03 1.21 1.23 | 1.10 0.90 1.08 1.11 |
| 1945 nylon, weight that breaks it, 5 / 10 ft, lb | from 278 / 298, up to 328 | 247 / 249 | 231 / 233 | 254 / 269 |
| 1976 polyester, peak / measured | 1 | 0.92 0.93 | 0.96 0.97 | 0.88 0.89 |

- **Kept: the relaxing part, nylon only, instead of the rate factor** (`src/material/timeEffects.ts`, Chain.updateTension,
  chainGPU). The power form fits as well, but follows the momentary rate, which jitters in the chain.
- **Only past the largest load so far.** A plain relaxing branch would also damp every later cycle; the measured
  nine-drop rope gives back nearly all of the later drops' energy. Below the largest load the rest of the
  extra force falls and rises with the law's force and keeps dying away, so no cycle gains energy from it.
- What the old factor was made for (a stiffer rope at 3 s than at 100 s periods, at 0.4-1.5 % of the break load;
  almost nothing at higher loads) is no longer in the model.
- **In the chain:** 80 kg, factor 1 on 1.3 m: peak 9.27 -> 8.31 kN, stretch 27.1 -> 23.6 %. 1976 lanyards on our
  nylon, weight scaled by break load: 1.21 -> 1.13 and 1.36 -> 1.33 (other products, stretchier than ours).
  300 kg settles to +-0.03 kN (was +-0.09), 225 kg to +-0.03 (was +-0.01).
- **The extra force is taken at the strain of the moment.** The first version carried it as a factor on the law's
  force from the substep before. That late factor fed small swings: a nylon rope over the 3 cm bar with
  weights 1.5 : 1 (friction holds up to 1.87 : 1) swung on and crept 12 mm/s for good. Now `Chain.withFast` /
  `withFast` (GPU) works it out from the law's force of each evaluation: the swing dies out (+-1 N after
  10 s, +-45 N with the old rate factor) and the rope holds. On the pole at 4 : 1 nylon slips 12-19 mm in 2 s
  (was 32).
- **Not better: the energy given back after the first catch.** Nine-drop rope: 35 % measured, 44 % before,
  24 % now. Its knots take more than half of the energy, so it does not decide it.
- Same as before for steel, polyester, shock cord and the bungee jump, to the last digit printed. GPU = CPU.
- **Found on the way: the learned nylon loses its set above 27 % strain** (next section). It spoils the later drops of the
  nine-drop test: from the fourth on they mean nothing, before this change too.

## Retraining: what it would fix and what not (2026-12-23)

Set and loss after a first loading, learned law against the fibre data it was trained on:

| | in the data | learned law | gap |
|---|---|---|---|
| nylon | nine full unloads: 2.5-6.8 % and 20.3-24.2 % strain, set 11.4-13.6 % at the top | set 9.9 % at 20 %, 10.6 % at 25 %, **2 % at 28 %, 0 above** | nothing between 7 and 20 % and above 24.2 % |
| polyester | twelve, up to 9.0 % | within 0.4 % strain | none that shows |
| steel | "Near-break cycles" | set grows steadily | none that shows |
| shock cord | five; dataset ends at 140 % strain | nearly no loss on a repeated full cycle (fibre model 17 %) | past 140 %; repeated cycles (by hand in the bungee scene) |

Plan, in order; each step is one round, kept only if every rope's old tests hold:

1. **Nylon near the break** (done the same day, see "Nylon keeps its set up to the break"). About 25 more straight cases spread over 2-24 % and 15 that unload from 24-30 %,
   then train nylon alone. 1.5 min a case, ~15 min of training, then the checks: 2-3 h together. The last attempt
   (five near-break cases) fixed the top and lost the set at small strain: hence the cases at small strain,
   and both ends are the test. Shows in repeated drops above ~85 % of the break load.
2. **Shock cord to 175 %.** The fibre simulation is converged up to there at 4 iterations. Straight cases again
   with the limit at 175 % and more repeated cycles; 30-45 min a case at 140 %, so 9 cases take a night (8-10 h).
   Then the warning moves to 175 % and the hand-made loss can go if the law has it. Beyond 175 % training does not help:
   the fibre simulation itself breaks at the clamp there, so the way to the break load stays by hand.
3. **Bending under tension**, all ropes (the bending table is taken at zero tension). No visible error: not planned.

Retraining would not help: drop peaks (the fibre simulation has no rate effect; the measured drops above
are the only source), rope against rope, knots, steel's impact peaks.

## Automatic resolution (2026-12-23)

`demo/resolution.ts`: when pictures come slower than about 48 per second for 2 s, the drawing resolution goes
down in steps (85, 70, 55 % per side, not under 0.7 drawn pixels per CSS pixel); the finest step about as fast as
the best stays. If no step is faster (a browser held at 30 fps, a busy processor) it goes back to full and
does not try again. The header shows the resolution while it is reduced. The physics is untouched.

Checked: `tools/resolution_test.ts` on nine simulated machines; in the browser at 30 fps (tried 85 and 70 %, went back)
and the picture at 70 %. **Not checked on a slow machine**; the one it is meant for is a MacBook Air M2.

## Scenes: weights that suit the rope, a higher bar, hanging still (2026-12-23)

- **Weight slider.** It ended at 2500 kg for every rope, so most of its travel broke nylon and let the shock cord
  down to the floor. It now ends at 1.15 times the picked rope's break load (nylon and polyester 1100 kg, steel
  2800 kg); the cord at 5 kg, about its trained stretch (the settling cord reached 146 % at 6 kg, 155 % at 8 kg). Another rope keeps
  the slider's place, so its share of the break load. Drop scenes end at 300 kg, the four-rope and tow scenes
  stay at 2500 kg. In the hanging and bar scenes the cord is shorter (1.2 and 1.6 m).
- **Bar scene.** The bar can be set to 2.4, 3.2 (default) or 4 m; the tie post goes up with it, so the rope's start is the
  same. At 67 % of the break load the weights hang clear at every height (nylon at 4 m: 1.7 m up).
- **Bungee, "Hang still".** The bounces need about a minute to die out (still +-0.8 m at 40 s, +-0.3 m at 60 s). The
  button runs the same jump unseen, brakes body and cord (2.5 /s) once the cord has turned the fall round, and
  shows it from rest without the brake; 4-5 s of waiting here. 75 kg on 50 cords: 23.5 m of cord, 57 % stretch.
  The new "Wide" camera shows it from the bridge to the jumper.
- The interface is in English, as the repository is; numbers have a decimal point.

## Nylon keeps its set up to the break: model v14 (2026-12-23)

The published nylon (v11 networks) lost its set above ~27 % strain, so a rope dropped on again and again
went slack at zero stretch from the third drop on and its peaks became erratic.

**Cause: the weights of the training batch, not the data.** Every scenario had an equal part of a batch, so
the five near-break cases (axhi) counted as much as the twenty ordinary pulls: with them the set was lost at
small strain, without them at large strain. `train.py` now takes all straight pulls as one group (2 parts of a
batch) and draws their rows evenly over the largest strain so far and over loading / unloading.

**New data.** Scenario `axst` (`dataset.py`): 40 nylon pulls whose unloadings fill 2-29.5 % strain evenly, each
with a repeat to 60-100 % of the last peak. 47 min for all, three at a time.

Strain where an unloading rope goes slack, by the strain it unloads from (fibre simulation: at 1 % of the break load):

| from | fibre simulation | v13 (published) | v14: old data, new weights | old + new data, new weights |
|---|---|---|---|---|
| 16 % | 9.2 % | 8.4 % | 8.8 % | 9.3 % |
| 20 % | 11.4 % | 9.9 % | 11.1 % | 11.5 % |
| 24 % | 13.5 % | 10.8 % | 13.3 % | 13.5 % |
| 28 % | 15.7 % | 2.0 % | 15.6 % | 15.8 % |

Force error over the 40 new cases, which neither v13 nor v14 has seen (rms, % of the break load): unloading from
20-24 % 0.76 -> 0.59, 24-27 % 1.56 -> 0.88, above 27 % 2.72 -> 1.55; loading slightly worse at 12-20 %
(0.30-0.42 -> 0.43-0.61).

**Why the net with the new data is not the published one.** It fits best (1.55 -> 0.85 above 27 %, on the held-out cases), but small
cycles at 3 % strain give back 1 % more energy than they take. A 30 kg weight on it does not come to
rest (0.05-0.48 kN after 10 s; v13 0.25-0.34, v14 0.27-0.33), and over a 6 cm bar 20 against 30 kg creeps 45 mm in 2 s where it should
hold (v14 3 mm). The branch terms of the loss are absolute, in % of the break load, so they do not see loops at 2 %
of it. No further round was made. If one is: weigh the loop term by the force, or have the law never let a
reloading branch fall below the unloading one. (v14 has a loop of -1.3 % too, at 1.5 +- 0.3 %; it does not show in these tests.)

**Cut nylon keeps its table.** The strength of a cut section comes from the utilisation net, which differs from
training to training: for 1 yarn / 3 yarns / a strand v11 0.93 / 0.78 / 0.62, v14 0.91 / 0.88 / 0.64, with the new data 0.80 / 0.64 / 0.41, cut
tests 1.03 / 0.73 / 0.68. The model file carries the v11 table for nylon (`cut_table`), so the cut scene is as before.

**To export v14 again:** its set table comes from the features without the 40 new cases
(`data/features/rope3_v13.npz.bak`; point `TR_FEAT` at a folder with that file as `rope3.npz`). `rope3.npz` now holds the new cases.

**Chain tests, v13 -> v14** (`runs/train_v14`; polyester, steel and shock cord are byte for byte v13):

- Nine drops (43.6 kg, 0.8 m on 0.8 m): peaks 5.6, 7.9, 8.8, 8.2, 8.1, 7.7, 5.8, 5.5, 7.8 -> 5.7, 7.6, 8.5, 9.5, 9.2, 9.5, 9.3, 9.5, 9.4 kN: they rise and
  level off, as measured (+67 % at the fifth drop, here +62 %). From the fourth on they are past the break load (these runs do not break).
- Slowly loaded rope: breaks at its weakest piece (0.955, 0.872, 1.134 of the break load for three draws; v13 gave way at
  0.905, 0.867, 0.904, because the set jumped).
- Settling: 100 kg 0.94-1.03 -> 0.98-0.99 kN, 225 kg +-0.04 -> +-0.05, 300 kg and 600 kg as before.
- Within 3 %: single drops, drop scene, lanyards, tow scene, hand. Capstan holds at 1.5 : 1 and slides at 2.5 : 1 as before. Pole at most 0.95 kN.
- Bending 10 % softer (cantilever 0.2 m: 38 -> 43 mm), within what one training differs from the next.

## Shock cord to 175 %: data in parts (started 2026-12-23)

- **Cases.** `axlk` in `dataset.py`: 12 straight cases whose first peaks fill 115-175 % strain. Even ones load to 0.7-1.0 of the
  peak again and unload (the bounces of a jump), odd ones are pulled on past the peak to 175 %. The order spreads any
  first few over the whole range, so a part of the set is usable. 300 records per 250 % instead of 150: the lock is steep.
- **Stop and resume inside a case.** `run_case(checkpoint=..., stop=...)` saves the solver, the drive and the records
  every 5 minutes and at a stop; `gen` run again goes on from there. A nylon case stopped twice differs
  from an uninterrupted one by as much as two uninterrupted ones from each other (load 0.1 N of 1090).
- **To go on:** three at a time, in `ml/`:
  `DS_PART=k/3 DS_SCENARIOS=axlk DS_START_UNTIL=23:15 DS_UNTIL=23:55 .venv/bin/python scripts/dataset.py gen 0 12 elastic`, k = 0, 1, 2.
- **Force along the rope while it locks.** Even to 165 % (76-78 N at 161 %), then the sheath locks from the ends inwards: at 174 %
  137 N next to the ends (local strain 1.72), 95 N in the middle (1.83); even again on the way down (77 N at 165 %).
  Tested from a saved state, second loading to 171 %: at a third of the speed it is uneven by 7 instead of 13 %, holding still
  takes it from 13 to 6 %; the mean hardly depends on the speed (91 / 90 N; held 96 N). So about half is the pull speed; the
  rest may be load that crosses a plane through contacts, which the section sum does not count (not tested). Slower pulls would
  triple the run time for the same mean, so the speed stays. The rows of single slabs do not give one force per
  strain there (at a local 1.71: 94 +- 16 N): **use the means of force and strain over the free length** for these cases in `features.py`.
  Above ~170 % expect about +-10 %.
- **Then:** add `axlk` to the straight scenarios of `train.py` (and to the shock cord's set table in `export_model.py`),
  retrain the shock cord alone, check it against its old tests and the bungee jump.

Code for the training is ready (tried on the one finished case with 300 steps, in a scratch folder):
`features.py` gives all slabs of an `axlk` record the mean strain and mean tension of the free length
(`MEAN_ALONG`; all rows of the old 25 cases unchanged, `FT_OUT` sets the output folder), `axlk` belongs to
the straight pulls in `train.py`, and `export_model.py` reads the shock cord's set table from `ax` + `axlk`
(`SET_CASES`). An export with a new shock cord leaves the other three ropes' entries and weights identical.
The held-out case is `axlk_009`. Training needs no GPU to speak of: 300 steps took 30 s on four CPU threads.
First look at the law: 78 N at 160 %, 87 N at 170 %, 108 N at 175 % on a first loading. The hand-made lock
of the bungee (`LOCK` in `demo/rope/bungeeSim.ts`) adds 62 N at 175 %; against the slope below the lock
the data shows only about 25 N there: to be refitted from 175 % on when the new law is in.

### Shock cord to 175 %: training (2026-12-24, NOT taken over)

All 12 cases are done, no fibre broke. Two rounds of 6000 steps (13 min on 4 threads each), features in
`ml/data/features_lk`, runs `cord_lk`, `cord_lk_f3` (loss as before), `cord_n10`, `cord_n10_f3`, `cord_n04` (tension
measured against 0.1 / 0.1 / 0.04 of the break load). `_f3` holds out case 3 instead of 9. **The demo keeps v14.**

First loading of the held-out case 9, N:

| strain | fibres | v14 (trained to 142 %) | cord_lk | cord_n10 |
|---|---|---|---|---|
| 140 % | 67.8 | 68.3 | 70.0 | 69.8 |
| 150 % | 72.1 | 72.3 | 75.7 | 75.3 |
| 160 % | 76.8 | 76.2 | 81.9 | 81.2 |
| 170 % | 86.1 | 79.6 | 87.8 | 87.2 |
| 175 % (+-0.8) | 113.2 | 81.1 | 90.8 | 90.5 |

- **v14 is right up to 165 %**, 23 points past its training, and misses the lock.
- **The new models round the lock off**: 3-5 N too high at 150-165 %, 23 N too low at 175 %. The same in all five runs,
  whatever case is held out and however the tension is weighted, so weighting is not the cause. The slope goes
  from 45 N to about 1000 N per unit strain within 0.1 of strain, and a case has only 7-9 first-loading records above
  170 % (cells of the sampler do not tell first loading from loading again). Which of the two it is was not tested.
- **The weighting is worth keeping** (`N_SCALE` in `train.py`, shock cord only). Rms error, v14 -> cord_n10: pin 4.2 -> 1.6 N,
  slide 7.2 -> 5.7, two pins 2.4 -> 1.6, cut 1.6 -> 1.0, unloading from 143-170 % 2.6-3.0 -> 0.9-1.5. No loop creates
  energy beyond 0.05 % of its work (v14: 0.5 % at 60 % strain).
- **The hand-made lock is too stiff** where there is data now: v14 + `LOCK` gives 109 / 121 / 143 N at 172 / 173 / 175 %, the
  fibres 92-93 / 96-98 / 106-118 N.
- The control on the old data (`cord_ctrl`) trained but was not saved: fold 9 holds out no old case, and the report fails on it.

**Decided 2026-12-25: no further round.** The bungee's usual jump stays below 142 %, so a better law there would hardly be
seen. v14 stays and only `LOCK` was refitted (next section).

### The bungee's lock curve, refitted (2026-12-25)

**The two fibre data sets do not disagree, their strains do.** The pulls of `shockcord_converge` gave 145-148 N at 175 %, the
`axlk` cases 106-118 N. The first strain is clamp travel over gauge, the second the mean over the free length, which stretches
more than the ends near the clamps: 1.766 when the clamps are at 1.75. At the same clamp travel the `axlk` cases read
133-136 N. A chain segment's strain is the cord's own, so `LOCK` must be over that; it was over clamp travel.

- **Now:** mean of the seven `axlk` cases to 177 %, then the 8 and 16 iteration pulls with their strain moved by the same
  1.8 points (assumed constant, not measured above 177 %), then as before straight to 1.11 kN at 213 %.

| own strain | 160 % | 170 % | 173 % | 175 % | 176.6 % | 179.8 % | 183.8 % | 186.8 % |
|---|---|---|---|---|---|---|---|---|
| fibres, N | 77 | 86 | 97 | 112 | 135 | 207 | 310 | 395 |
| demo before | 78 | 89 | 123 | 146 | 182 | 254 | 364 | 443 |
| demo now | 78 | 86 | 96 | 111 | 135 | 208 | 310 | 395 |

- **The jump:** 75 kg on 40 cords unchanged (151 %, 3.29 g); on 20 cords 185 -> 188 %. Bundles of 10 and more hold at 9.0-9.25 kg per
  cord and break from 10.0 (two strength seeds each; before from 10.5), so the panel's limits (9 / 10) stay.
- **A break near the bridge comes early** (203 instead of 215 % for 75 kg on 7 cords, old and new curve alike): where the weakest segment
  is next to the anchor, the stretch wave running up the cord meets it first.
- In the laboratory the shock cord is still the plain v14: past the trained strain `makeForce` goes on linearly with at least half the break
  load per reference strain, so that overloaded segments stiffen until they break. For the cord that is far too stiff (214 N at 170 %,
  fibres 86 N). Its weights there are limited to 5 kg (91 % when hanging) and the panel warns past the range. `lockedCord` clamps the strain, so the
  bungee does not see this.

### A pass through all scenes before the freeze (2026-12-25)

Every scene opened, loaded and, where it can be, pulled by hand: no console errors, nothing broke by itself, the coil round the pole
comes to rest. Three things a viewer would notice, fixed:

- The menu at the top could not be read in front of the bright windows (tow scene).
- The free rope began behind the panel.
- **The fibre recordings were of the first test ropes of 2026-12-13**, not of the products: nylon broke at 4.5 kN there and at 8.9 kN in every
  other scene. `ml/scripts/replay.py` now pulls the products (15 cm, solver settings of the training data) and replaces
  `export_web.py`; the scene got the same panel as the others.
  Largest loads of these single pulls, mean of five sections: nylon 7.98 kN (the demo's break load is 8.90), polyester 8.75 (9.00), steel
  23.09 (23.10). The shock cord stops at 175 % clamp travel with 161 N; the 25 cm pulls of the lock study read 145-148 N there
  (probably the larger share of the clamps in a 15 cm piece; not checked).

**A rope over a thin bar held more than its panel said** (nylon 8.1 kN against 6.6, steel 20.0 against 17.5, 1 cm bar). Partly this rope's
luck, partly an error: the size correction of the few segments on the bar ((run / m)^(1/M), "What the chain does" above) grew
with the wrap up to 180 degrees, and the demo's rope wraps 107-120. It is now in full from 45 degrees (`Chain.bend` and
`chainGPU.ts`). `tools/bar_test.ts` got `BAR_WRAP`, `BAR_MU`, `BAR_SEED` and `BAR_ONLY`. Break over the bar / MBL, 81 nodes:

| Rope | D/d | wrap | friction | ropes | before | now | table |
|---|---|---|---|---|---|---|---|
| Nylon | 1.67 | 110 | 0.25 (the demo) | 10 | 0.87 | 0.79 | 0.73 |
| Steel | 2 | 118 | 0.25 (the demo) | 10 | 0.86 | 0.82 | 0.76 |
| Nylon | 1.67 | 110 | 0 | 6 | 0.75 | 0.69 | 0.73 |
| Steel | 2 | 120 | 0 | 6 | 0.80 | 0.76 | 0.75 |
| Polyester | 8 | 110 | 0 | 6 | 0.91 | 0.89 | 0.98 |

Without friction the rope slides as it stretches and more of its segments pass over the bar, so a weaker one is found there; the
correction only knows the segments on the bar at one moment. Nothing changes at 180 degrees or off a bar.

**Frozen.** From here on the model (v14), the chain and the fibre simulation are only touched for an error that shows.

### The break wall (2026-12-25)
A scene for two things: the same product under the same drop breaks in one rope and holds in the next, and what many ropes cost on the
graphics card and on the processor. `demo/wall/`: up to 64 ropes (more would be too much for an average computer), 1 m each, a
weight let go 0.5 m above the taut point, shown 4x slower, as in the drop scene, or 2x slower, or in real time. No new physics and no new model.

**GPU**: one `ChainGPU` with a copy for each rope. New there: `strengths` (each copy its own random strengths), `readCopies`,
`setNode` / `place` for some of the copies, and `timing` (timestamp-query round the compute pass). Without these options nothing changes.
**CPU**: `Chain`, the ropes shared among worker threads (all but two of the computer's).

**31 nodes instead of the drop scene's 41** (`tools/wall_test.ts`, CPU, 0.5 m, four drops in a row for nylon, three for the others):

| Rope | kg | peaks with 31 nodes, kN | with 41 |
|---|---|---|---|
| Nylon | 81 | 5.69 8.10 9.68 10.09 | 5.70 8.10 9.66 10.08 |
| Nylon | 150 | 8.70 12.53 11.44 11.76 | 8.70 12.52 11.47 11.89 |
| Polyester | 81 | 8.86 10.34 10.52 | 8.86 10.38 10.59 |
| Steel | 20 | 20.8 19.1 20.9 | 19.7 19.8 18.6 |
| Steel | 5 | 8.4 9.1 6.7 | 7.0 7.3 8.4 |

(Breaking switched off.) Steel's peak wanders with either; the lighter the weight, the more. Broken in the first drop: nylon 120 kg 0 of
32 with 31 nodes and 1 of 32 with 41, polyester 81 kg 18 and 15. The starting weights break 25-55 % of the ropes at once: nylon
150 kg 17 of 32, polyester 81 kg 18 of 32, steel 48 kg 19 of 64 (at 60 kg all of them).

**GPU against CPU in the demo**: the same ropes break in the same drop, at loads at most 1.1 % apart (nylon 64 ropes in two drops,
polyester and steel 32 in one).

**Time for the ropes in one picture** (24 substeps, mean over a drop; RTX 4060 Ti by timestamps, 10 threads of a 12-thread processor by the
slowest thread; the page also drew its picture on the same card):

| Ropes | GPU | CPU |
|---|---|---|
| 16 nylon | 4-5.5 ms | 6 ms |
| 32 polyester / steel | 3.9 / 3.3 ms | 9.8 / 13 ms |
| 64 nylon | 4.6-5.4 ms | 19-20 ms |
| 64 nylon, 2 threads | | 52 ms |

The graphics card hardly notices the number of ropes; the processor's time grows with it. For a few ropes the two are close. When the ropes
take longer than a picture lasts they move slower (34 % of their speed in the last row), break the same, and the panel names a smaller number.
Other computers are not measured.

The table is for 4x slow motion, one step of 1/240 s (24 substeps) per picture. In real time a picture takes four of the same steps, so
the same ropes break at the same loads (within 0.01 kN, 16 nylon) and only the time grows: 16 nylon ropes 9.5 ms on the GPU, 64 ropes
16 ms on the GPU (just fits, with the page at 30 pictures per second) and 70 ms on the CPU, which then moves them at 26 % of their speed.

The panel's times are the mean of the last second of pictures. They were the mean since the drop, which crept up for a minute with
steel: 64 steel ropes with 50 kg take 3-6 ms on the GPU in the fall and the catch, reach 11 ms after some 10 s on the screen and stay
there (measured for 32 s); on the CPU 17-23 ms, then 16 ms. Why the GPU takes 10-11 ms at rest with 48 and 50 kg, but 5 ms with 20 or
35 kg (at most one broken at 35) and with 150 kg (all broken), was not found.

Known and left as it is (the physics is frozen): after the catch a weight on steel can keep a small bounce that does not die down
(`tools/wall_rest.ts`, CPU, 1 m, ropes made unbreakable). With 50 and 52 kg the tension goes on between 0 and twice the weight, with 45 kg
between 0.07 and 0.78 kN, for the 10-16 s computed; it does not grow, and the weight moves by about 1 mm. With 48, 60, 80 and 120 kg it
dies down in 2-10 s, as it should. Something feeds the small loops about as much as the damping takes; what, was not looked into.

The rack is `testrack()` in `art/workshop/workshop.py`.

### The bungee jump on other ropes, and the speed of the drops (2026-12-25)

**Other ropes.** The same leap (15 m, 75 kg by default) on 1, 2 or 4 ropes of nylon, polyester or steel, with their learned laws as they are.
Nothing in the laws or the chain changed; the shock cord's jump takes the same steps as before (75 kg on 50 cords: 126 %, 2.70 kN).
A stiff rope needs finer steps, because rope and body exchange their force once a step and the ring between them is light: with 8 steps of
24 substeps per 1/60 s one steel rope stretched 10 % and two out of three bundles went wild. `BungeeSim` now takes 8 steps of 4 substeps while the
rope is slack, 48 of 4 from 93 % of its length until 0.6 s after it comes taut, and 12 of 4 later. Largest pull on the jumper (every small step counts),
`tools/bungee_scene.ts` with `BS_ROPE`:

| Jump | 48 steps | finer (96; steel 128) |
|---|---|---|
| 75 kg, 1 nylon | 7.08 kN (9.6 g) | 7.11 |
| 50 kg, 1 polyester | 8.55 kN (17 g) | 8.62 |
| 50 kg, 1 steel | 22.1 kN (45 g) | 22.5 |
| 75 kg, 1 steel | 22.5 kN, breaks | 22.5, breaks |
| 75 kg, 4 steel | 71.9 kN (98 g) | 72.9 |

Weight per rope that held and that broke (weakest place at the mean break load, as for the bundle): nylon 90 / 105 kg, polyester 50 / 65 (55: one
rope held, two broke), steel 50 / 65 (55: the same). In between the panel says "borderline".

No force record of a person falling 15 m on such ropes was found, so the numbers are the model's alone. The limit in the panel is OSHA 29 CFR
1926.502(d)(16)(ii): at most 1,800 lbf (8 kN) on a worker in a body harness
(https://www.osha.gov/laws-regs/regulations/standardnumber/1926/1926.502). It is not a limit for ankles, and the panel says that the jumper hangs by them.
The body model knows no injuries; none are shown.

A stiff rope's jump is shown once 120 frames are ready (about 1 s), because its catch takes longer to compute than to watch. The worker prepares the
other ropes' set tables while it is ahead. In the demo no picture had to wait any more (steel, first jump after loading; before: 52).

**Speed.** The drop and the classic / learned scene can be shown 4x slower (as before), 2x slower or in real time. As in the break wall the step stays
1/240 s and a faster picture has more of them: classic 6.02 / 6.02 kN and learned 5.71 / 5.71 kN for nylon at 4x and in real time. In real time
the automatic slow motion near a break is off.
Measured with the browser pane in view: the classic scene (CPU) keeps up at 60 pictures per second. The four ropes of the drop scene that can touch
(GPU) do not: four steps per picture filled the card's queue and the page fell to 11 pictures per second. `GpuChain.waiting` now holds back new
steps, the picture stays at 60, the ropes run at about 80 % of real time on the RTX 4060 Ti, and the panel says so.

### Going from scene to scene (2026-12-25)

The picture stood still for 1.6-2.1 s when a scene with another number of ropes was opened for the first time (hang, drop, tow, cut, compare;
RTX 4060 Ti, longest gap between two pictures). The chain's WGSL had the item capacity written into it, which depends on the number of segments, so
each kind of scene compiled the whole program anew, and `createComputePipeline` holds the page up meanwhile.

- The capacity is now a constant in the uniform buffer (and the last word of `args`): one program for all chains, compiled once per device.
  `prepareChainGPU` does it in the background when the page starts. `gpu-check.html`: GPU as CPU, no shader errors. Old and
  new program side by side take the same time (1 / 64 / 1024 ropes: 2.6 / 10.6 / 154 ms per 1/60 s for both).
- `stiffnessFloor` is computed once per rope kind, not for every chain (7 ms each: 64 ropes in the break wall took 0.5 s). Same values.
- `demo/veil.ts`: the picture fades out, the scene is loaded, compiled (`compileAsync`) and set up under a cover with its name, and fades in
  after three pictures. The scene's clock stands still until then. The menu and the panel stay usable. The cover also hides the page's start and the
  reload between the scenes and the fibre viewer.

| Opening | before | now |
|---|---|---|
| a laboratory scene for the first time | still for 1.6-2.1 s | covered for 0.2-0.5 s |
| again, or the bungee jump | short stumbles | covered for 0.2-0.4 s |
| the fibre viewer, and back (reloads the page) | not measured | about 1 s and 2.5 s |
| the page itself (development server) | not measured | 2.6 s (bungee), 4.5 s (drop) |

After the cover lifts no gap over 40 ms was left in these changes, nor when choosing 64 ropes or another rope. A first close-up, the first use of the tension
colours and "Start over" with four ropes still cost one gap of 50-120 ms.

### The faster computer (2026-12-25)

The break wall on a MacBook Air M2, in real time (four steps a picture; ms per picture, read off the panel; the limit is 16.7):

| Ropes | M2 GPU | M2 CPU | RTX 4060 Ti | desktop CPU, 10 threads |
|---|---|---|---|---|
| 16 | 54 | 28 | 9.5 | - |
| 32 | 78 | 58 | - | - |
| 64 | 150 | 105 | 16 | 70 |

There the processor wins at every number of ropes, and only slow motion (a quarter of the work) keeps up with 16. The laboratory opened on the GPU
everywhere, so a short trial now picks the computer, under the cover of the scene change:

- `demo/wall/engines.ts`, `trial`: 16 ropes that are just catching their weights. If the GPU does a step in 4.2 ms it stays; else the processor's
  threads are tried too, and taken if they need less than 0.7 of the GPU's time.
- `demo/rope/trial.ts`, for the other scenes, by the number of ropes: the processor if it needs less than 0.7 of the GPU's time and at most 8 ms a step,
  since there it works on the page's own thread. So scenes with 3-4 ropes stay on the GPU; the drop always does (real time is four steps a picture).
- An idle RTX 4060 Ti needs some 300 ms of work to raise its clock and is up to ten times slower until then; the first version of the trial took the
  processor for faster there. The GPU therefore gets up to 600 ms.
- What the visitor picks by hand stays. The panel no longer advises the slower computer.

Checked on the desktop (GPU chosen for the wall, 1 and 2 ropes) and with the GPU slowed down on purpose (CPU chosen for the same). First visit to the wall
covered for 0.7 s (GPU) or 2.2 s (both tried), later ones for 0.2 s. Not yet seen on the M2. Also new: the ropes slow down instead of filling the
card's queue at one step a picture too, not only at two or four.
