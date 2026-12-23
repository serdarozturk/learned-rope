# learned-rope

Rope, cable and elastic cord simulation on WebGPU (demo in three.js), with material
behaviour (nonlinear stretch, bend/twist coupling, strand damage and breaking)
learned from an offline fiber-level reference simulator.

Sibling project of [three-drape](https://github.com/serdarozturk/three-drape).

## Layout

| Path | What |
| --- | --- |
| `ml/` | Python (uv, 3.12): reference simulator on Warp, dataset generation, PyTorch training, weight export |
| `src/` | TypeScript library: rope solver (WGSL compute) and learned material model inference |
| `demo/` | Interactive demo (grab, drag, hang weights, tension heatmap, breaking) |
| `public/` | Learned weights (`model/`), recorded fiber-level pulls (`tensile/`), bungee scene (`bungee/`), laboratory workshop (`workshop/`) |
| `docs/` | Notes and measurements |

## Plan

1. **Reference simulator** — fiber-level rods (Cosserat / discrete elastic rods) with contact,
   friction and per-fiber strength (Weibull). Materials: 7-wire steel cable, 3-strand twisted
   rope, braided nylon, elastic (strain-stiffening) cord. Scenarios: tensile test, hanging load,
   dragging, shock load.
2. **Training** — a small network that maps rod strains (stretch, curvature, twist, damage
   history) to energy and damage, so a single coarse rod reproduces the multi-strand behaviour.
   Optional: a NeDO-style learned step solver.
3. **WebGPU tool** — real-time rod solver that uses the learned material, with interaction
   and a side-by-side comparison against the classical model.

## Run

The web demo needs only Node.js (20.19 or newer, or 22.12 or newer) and a browser with WebGPU: a current Chrome
or Edge, or Safari 26. The learned weights and all scene files are in the repository; Python and an NVIDIA
card are needed only to run the reference simulator or to train.

```bash
npm ci
npm run dev        # then open http://localhost:5173 on the same computer
```

Browsers offer WebGPU only on `localhost` or over https, so the network address that Vite also prints
does not work from another device.

```bash
# python
cd ml
uv sync
uv run python scripts/check_gpu.py

# learned material for the browser: train (one network per rope), export to public/model/,
# check the browser inference against PyTorch
uv run python scripts/train.py                 # TR_OUT=runs/train_v8
uv run python scripts/export_model.py runs/train_v8
cd .. && node tools/check_model.ts
# drop test on the demo chain (material, kg, fall m, rope m, mass scale, time|notime, seconds)
npx esbuild tools/drop_test.ts --bundle --platform=node --format=esm --outfile=/tmp/drop.mjs \
  --define:import.meta.env.BASE_URL='"/"' && node /tmp/drop.mjs nylon_learned 80 1.3 2.6
```
