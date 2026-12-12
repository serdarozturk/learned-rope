# Notes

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

Material values are typical handbook numbers, not fitted to a product yet. Next: calibrate
against published minimum breaking loads and elongation of real ropes (EN 12385 steel,
ISO 2307 / Cordage Institute synthetic ropes, bungee datasheets).

Known limits:
- No creep / rate dependence, no temperature or wet strength loss.
- Broken pieces keep rubbing (pull-out friction), so force stays at a few % of peak.
- Mass scaling makes these runs quasi-static only. Dynamic scenarios need real masses.
