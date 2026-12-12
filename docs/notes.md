# Notes

## Phase 1: reference simulator, first tensile tests (2026-12-12)

Solver: `ml/rope_sim/solver.py`, XPBD Cosserat rods on Warp, red/black Gauss-Seidel per fiber,
capsule contact with friction, Weibull per-segment break strain, mass scaling for quasi-static
tests (omega*dt = 0.5). 6 cm specimens, 3 mm clamps, 1.2 mm segments.
Run: `cd ml && uv run python scripts/tensile.py && uv run python scripts/export_web.py`.

![tensile](tensile.png)

| Rope | Fibers | Peak force | Strain at peak | Run time (4060 Ti) |
| --- | --- | --- | --- | --- |
| 1x7 steel strand, 0.5 mm wires | 7 | 5.59 kN | 0.72 % | 24 s |
| 3-strand nylon, 0.4 mm yarns | 21 | 1.84 kN | 14.9 % | 61 s |
| braided polyester sheath + core | 15 | 3.00 kN | 7.1 % | 50 s |
| elastic cord, 7 rubber strands | 7 | 24 N | 185 % | 55 s |

Checks:
- Steel: slope in the loaded range ~8.9e5 N vs the analytic ~9.9e5 N
  (sum of EA * cos^3(lay angle), lay angle 16 deg). The first ~0.2 % is softer while helical wires
  seat against the core (constructional stretch). Wires break at the material break strain and
  the strand fails in steps.
- 3-strand nylon: loaded slope ~1.46e4 N vs ~1.5e4 N analytic (two lay angles of ~24 deg).
  Peak is ~39 % of the summed yarn strength; real twisted ropes reach about 50-65 %.
- Elastic cord fails at ~2x strain although the mean fiber break strain is 4.0: with Weibull
  m=6 and 50 segments per fiber the weakest link is ~0.52 of the mean. The material mean
  should be calibrated per specimen length if a target rope strength is wanted.

Known limits / next:
- The force is read from the material law (strain), not from the XPBD multipliers. With one
  iteration per substep the multipliers under-read the force by 1 / (1 + D / alpha~) (about 2x here).
- After full failure, broken pieces still rub (pull-out friction), so force stays at 1-5 % of peak.
- No plasticity (steel yield, nylon creep), no braided sheath on the elastic cord, mass scaling
  makes these runs quasi-static only. Dynamic scenarios (drag, shock load) need real masses.
