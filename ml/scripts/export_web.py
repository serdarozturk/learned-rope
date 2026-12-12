"""Export tensile results for the browser replay viewer.

Writes public/tensile/<name>.json (metadata, curves, topology) and <name>.bin:
  float32 positions [frames][particles][3], then uint8 broken flags [frames][segments].
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tensile"
OUT = ROOT.parent / "public" / "tensile"
MAX_FRAMES = 300


def export(path: Path):
    d = np.load(path)
    n = len(d["force"])
    idx = np.unique(np.linspace(0, n - 1, min(n, MAX_FRAMES)).round().astype(int))
    x = d["x"][idx].astype(np.float32)
    broken = d["broken"][idx].astype(np.uint8)
    seg_strand = d["strand"][d["fiber"]]
    meta = dict(
        name=str(d["name"]), material=str(d["material"]), gauge=float(d["gauge"]),
        frames=int(len(idx)), particles=int(x.shape[1]), segments=int(broken.shape[1]),
        strain=d["strain"][idx].round(6).tolist(), force=d["force"][idx].round(3).tolist(),
        n_broken=d["n_broken"][idx].tolist(),
        p0=d["p0"].tolist(), p1=d["p1"].tolist(), strand=seg_strand.tolist(),
        radius=d["radius"].round(7).tolist(), break_strain=d["break_strain"].round(6).tolist(),
        positions_bytes=int(x.nbytes),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{path.stem}.json").write_text(json.dumps(meta))
    with open(OUT / f"{path.stem}.bin", "wb") as f:
        f.write(x.tobytes())
        f.write(broken.tobytes())
    print(f"{path.stem}: {len(idx)} frames, {(x.nbytes + broken.nbytes) / 1e6:.1f} MB")
    return path.stem


def main():
    files = [DATA / f"{n}.npz" for n in sys.argv[1:]] or sorted(DATA.glob("*.npz"))
    names = [export(f) for f in files]
    (OUT / "index.json").write_text(json.dumps(sorted(set(names))))


if __name__ == "__main__":
    main()
