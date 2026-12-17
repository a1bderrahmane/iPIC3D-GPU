#!/usr/bin/env python3
"""Generate the GEM scaling inputs from template_GEM.inp.

Setups (same definitions as the earlier LUMI/Dardel campaigns):
  weak_1x    64^3 cells and 7x8x8 particles/cell/species per MPI rank
  weak_2x    as weak_1x but nyc doubled and npcely halved:
             2x field cells per rank, same particle count
  strong_1x  fixed 256^3 global mesh, box 40^3
  strong_2x  fixed 256x512x256 global mesh, npcely halved

The rank grid is built by doubling XLEN, YLEN, ZLEN in turn starting from 1x1x1,
which reproduces the earlier GEMweakN*/GEMstrongN* inputs exactly.

  python3 make_inputs.py                       # defaults: 8 ranks/node
  python3 make_inputs.py --ranks-per-node 4 --weak 1 2 4 8 --strong 16 32 64
"""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELL = 40.0 / 256.0          # cell size of every setup (box 40 for 256 cells)
WEAK_RANK_CELLS = 64         # cells per rank per direction in weak_1x
STRONG_CELLS = (256, 256, 256)


def rank_grid(ranks: int):
    if ranks & (ranks - 1):
        raise SystemExit(f"rank count {ranks} is not a power of two")
    g = [1, 1, 1]
    axis = 0
    while g[0] * g[1] * g[2] < ranks:
        g[axis] *= 2
        axis = (axis + 1) % 3
    return g


def setval(text: str, key: str, value: str) -> str:
    pat = re.compile(rf"^(\s*{key}\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    new, n = pat.subn(lambda m: m.group(1) + value + m.group(3), text, count=1)
    if n != 1:
        raise SystemExit(f"key {key} not found in template")
    return new


def fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def make(template: str, kind: str, factor: int, nodes: int, rpn: int, ncycles: int) -> str:
    g = rank_grid(nodes * rpn)
    if kind == "weak":
        cells = [WEAK_RANK_CELLS * gi for gi in g]
    else:
        cells = list(STRONG_CELLS)
        if any(c % gi for c, gi in zip(cells, g)):
            raise SystemExit(f"strong mesh {cells} not divisible by rank grid {g}")
    lengths = [c * CELL for c in cells]          # box length before the 2x change
    if factor == 2:
        cells[1] *= 2                            # 2x field cells in y, same box
    t = template
    for k, v in zip(("Lx", "Ly", "Lz"), lengths):
        t = setval(t, k, fmt(v))
    for k, v in zip(("nxc", "nyc", "nzc"), cells):
        t = setval(t, k, str(v))
    for k, v in zip(("XLEN", "YLEN", "ZLEN"), g):
        t = setval(t, k, str(v))
    t = setval(t, "ncycles", str(ncycles))
    if factor == 2:
        t = setval(t, "npcely", "4 4 4 4")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks-per-node", type=int, default=8)
    ap.add_argument("--weak", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--strong", type=int, nargs="+", default=[8, 16, 32, 64],
                    help="256^3 needs >= 64 ranks with 64 GB/GPU (does not fit on fewer)")
    ap.add_argument("--ncycles", type=int, default=100)
    ap.add_argument("--template", default=str(HERE / "template_GEM.inp"))
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    template = Path(a.template).read_text()
    for kind, nodes_list in (("weak", a.weak), ("strong", a.strong)):
        for factor in (1, 2):
            d = Path(a.out) / f"{kind}_{factor}x"
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("GEM*.inp"):
                old.unlink()
            for n in nodes_list:
                p = d / f"GEM{kind}N{n}.inp"
                p.write_text(make(template, kind, factor, n, a.ranks_per_node, a.ncycles))
            print(f"{d.name}: N = {' '.join(map(str, nodes_list))}")


if __name__ == "__main__":
    main()
