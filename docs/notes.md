# Notes

Scope, scenario list and the model design decisions: [roadmap.md](roadmap.md).

## Phase 1c: calibration against datasheets (2026-12-12)

Full table and sources: [calibration.md](calibration.md). 25 cm specimens of four real products,
mass per metre matched to the datasheet.

| Product | Datasheet | Simulation |
| --- | --- | --- |
| 6 mm 3-strand nylon (Marlow) | 8.34 kN avg; 20 % at 50 % load | 8.72 kN (+5 %); 18.8 % |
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
Run: `cd ml && uv run python scripts/tensile.py && uv run python scripts/export_web.py`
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
