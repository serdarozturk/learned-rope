# learned-rope

Rope, cable and elastic cord in real time in the browser (WebGPU, three.js). How each rope stretches,
loses energy, takes a permanent set and breaks is learned from a simulation of the same rope fibre by
fibre.

![A bungee jump under a steel arch bridge](docs/media/bungee.jpg)

> **Not a safety tool.** Do not use any result to decide whether a real rope, bungee or tow is safe.

## The demo

- **Bungee jump** (the page it opens with): a jointed body leaps 50 m above a river on a bundle of shock
  cords. Choose the jumper's weight, the number of cords and the camera, or skip to the end, where the
  jumper hangs still. Too few cords break, with a close-up of the weakest spot in slow motion. The same leap
  on nylon, polyester or steel shows why bungees are made of rubber: the panel compares each rope's largest pull with
  the limit for a fall-arrest harness.
- **Rope laboratory**: eleven test scenes in a workshop. Weights caught by four ropes, a wall of up to
  64 copies of one rope of which some break and some hold (computed on the GPU or the CPU, with both times shown), towing with a slack
  rope, cut ropes, ropes over a bar, round a bollard and between posts, a free rope on the floor, and the
  learned law next to a classic one. In most scenes the rope can be grabbed, pulled and thrown.
- **Fibre simulation**, the last entry of the laboratory's menu: recorded pulls of the same four ropes, fibre by
  fibre, the kind of data the model learned from.

![Four ropes after catching the same falling weight: nylon holds, polyester and steel broke, the shock cord let it down to the floor](docs/media/drop.jpg)

*The same 81 kg dropped 0.5 m on 1 m of nylon, polyester, steel and shock cord. Steel carries the most in
a slow pull and is the first to break here: it hardly stretches, so it has to stop the weight in a few
milliseconds.*

## Run it

Needs Node.js (20.19 or newer, or 22.12 or newer) and a browser with WebGPU: a current Chrome or Edge, or
Safari 26. The trained model and all scene files are in the repository.

```bash
npm ci
npm run dev        # then open http://localhost:5173 on the same computer
```

Browsers offer WebGPU only on `localhost` or over https, so the network address that Vite also prints does
not work from another device. The demo was developed on an RTX 4060 Ti and also tried on a MacBook Air M2; other computers are untested.

## How it works

1. **Fibre-level reference** (`ml/rope_sim`, Python, NVIDIA Warp). Every wire, or bundle of fibres, is an
   elastic rod with contact, friction, internal losses and its own random strength. Four ropes: 6 mm
   3-strand nylon, 8 mm braided polyester, 5 mm 1x7 steel strand and 8 mm shock cord, fitted to
   manufacturers' data sheets. They are pulled, cycled, bent over pins and cut, up to breaking.
2. **Learned material** (`ml/scripts/train.py`, PyTorch). One small network per rope maps stretch, bending,
   twist and loading history to an energy; the forces are its derivatives.
3. **Real-time solver** (`src/`, `demo/rope`). A chain of 31 to 81 nodes, 1440 steps per second, asks the
   learned material how each segment responds. Gravity, impact, friction, winding round a pole and contact
   of ropes with themselves and each other come from the solver, not from training. It runs on the graphics card (WGSL
   compute) or on the CPU; the two are checked against each other. The bungee jump uses the CPU.

Added by hand, not learned:

- the extra force of nylon in its first fast loading, and creep;
- the strength lost in a sharp bend (a table from the fibre simulation);
- in the bungee jump, the cord's loss on later bounces, and its force beyond 142 % stretch: a curve through the
  fibre simulation up to 187 %, then a straight line to the maker's break load. The jump the page opens with
  stays below 142 %.

## How accurate is it

| Check | Result |
| --- | --- |
| Slow pull, fibre simulation against the data sheet's break load | steel +2 %, polyester +7 %, nylon +13 % (the sheet's value is for spliced ends) |
| Learned model against fibre simulations it has not seen | force within about 1-2 % of the break load in straight pulls, 2-6 % over pins |
| 39 measured drops of climbing and rescue ropes, predicted from their own slow pulls | peak force 14 % too high on average; 0-2 % off with this project's rule for fast loading, which was fitted to these drops (0 % on ropes left out of the fit) |
| 15 measured drops of spliced nylon and polyester lanyards, predicted from their own slow pulls | nylon 9-17 % too high, about 5 % with the rule, unchanged; polyester 7 % too low (no rule) |
| Nine measured drops in a row on one nylon rope | peak force rises from drop to drop, as measured; it is too high throughout, mostly because the tested rope had knots |

The two rows with predictions from slow pulls test the method, not these four ropes. The rule for fast
loading applies to nylon only.

**What is not shown:** that the learned model is closer to reality than a classic one. It reproduces the
fibre simulation, including set and energy loss, but no published test found so far can tell the two apart.
No measured drop on thin steel rope and no force record of a real bungee jump was found either.

**Known limits**

- No knots or splices, and no wear, fatigue, temperature or water.
- The real-time rope does not carry twist: it cannot kink or unlay, although the networks have an input for it.
- Ropes do not touch the workshop's stands or the canyon walls.
- The shock cord is trained up to 142 % stretch. Its way to the break is an estimate: the fibre simulation breaks
  at the clamps there, not in the cord.
- After its first drop nylon gives back less energy than measured (24 % against 35 %).
- One specimen's strength is random, as in reality: the same drop can break one rope and not the next (the break wall shows it).

**Status:** finished as a demonstration. The model and the solver are frozen; only visible errors get fixed. Knots and
nets would be a separate version.

Details, sources and failed attempts: [calibration](docs/calibration.md), [literature](docs/literature.md),
[working notes](docs/notes.md), [scope and roadmap](docs/roadmap.md).

## Repository

| Path | What |
| --- | --- |
| `demo/` | The demo: scenes, interface, CPU chain (`demo/rope/chain.ts`), bungee jump (`demo/bungee/`) |
| `src/` | Learned material in TypeScript and the chain solver in WGSL |
| `public/` | Trained model, recorded fibre pulls, scene files |
| `ml/` | Python: fibre simulation, data generation, training, export |
| `art/` | Blender scripts that generate every model and texture of the scenes |
| `tools/` | Command-line tests and comparisons with measurements |
| `docs/` | Calibration, literature, notes |

`http://localhost:5173/gpu-check.html` runs the same cases on the CPU and the graphics card and compares
them (about four minutes).

## Train it again

Needs an NVIDIA card, [uv](https://docs.astral.sh/uv/) and, for the last step, Node.js 22.18 or newer. The training data is not in the repository; it
has to be generated first, which takes hours for nylon and steel and days for all four ropes.

```bash
cd ml
uv sync
uv run python scripts/check_gpu.py
uv run python scripts/dataset.py set 0 5 rope3 steel      # simulate; the script's header lists the options
uv run python scripts/features.py build rope3 steel
TR_OUT=runs/mine uv run python scripts/train.py rope3 steel
uv run python scripts/export_model.py runs/mine           # writes public/model/ (all four ropes needed)
cd .. && node tools/check_model.ts                        # browser inference against PyTorch
```

The published model (v14) combines networks from several runs; [the notes](docs/notes.md) say which.

## License

[Apache License 2.0](LICENSE). Copyright 2026 Serdar Ozturk. All 3D models and textures were made for this
project and are covered by the same license.

Sibling project: [three-drape](https://github.com/serdarozturk/three-drape).
