"""Write URDF + SRDF for a mounting:  gen_urdf --separation 0.6 --toe-in 0 --out robot"""
import argparse

from .mounting import Mounting
from .urdf_gen import generate_srdf, generate_urdf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--separation", type=float, default=0.6)
    ap.add_argument("--toe-in", type=float, default=0.0)
    ap.add_argument("--out", default="bimanual")
    a = ap.parse_args(argv)
    m = Mounting(a.separation, a.toe_in)
    open(f"{a.out}.urdf", "w").write(generate_urdf(m))
    open(f"{a.out}.srdf", "w").write(generate_srdf())
    print(f"wrote {a.out}.urdf and {a.out}.srdf for {m.name}")


if __name__ == "__main__":
    main()
