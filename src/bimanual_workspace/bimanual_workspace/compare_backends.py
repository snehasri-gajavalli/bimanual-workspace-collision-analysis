"""Cross-validate the NumPy capsule checker against the MoveIt 2 (FCL) sweep.

    run_experiment --dump-config sep0.60_toe00 --dump-path /tmp/samples.csv     # NumPy flags
    ros2 launch bimanual_workspace collision_sweep.launch.py ...               # MoveIt flags
    compare_backends /tmp/samples.csv /tmp/moveit_flags.csv
"""
import argparse
import csv

import numpy as np

COLS = ("self_left", "self_right", "inter_arm")


def _load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    q = np.array([[float(r[f"ql{i}"]) for i in range(6)] + [float(r[f"qr{i}"]) for i in range(6)] for r in rows])
    flags = {c: np.array([int(r[c]) for r in rows], dtype=bool) for c in COLS}
    return q, flags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("numpy_csv")
    ap.add_argument("moveit_csv")
    a = ap.parse_args(argv)
    q1, f1 = _load(a.numpy_csv)
    q2, f2 = _load(a.moveit_csv)
    if q1.shape != q2.shape or not np.allclose(q1, q2, atol=1e-6):
        raise SystemExit("the two files do not contain the same joint samples")
    for c in COLS:
        agree = (f1[c] == f2[c]).mean()
        print(f"{c:<11} agreement {100 * agree:6.2f}%   numpy={f1[c].mean():.3f}  moveit={f2[c].mean():.3f}")
    anyn, anym = f1["self_left"] | f1["self_right"] | f1["inter_arm"], f2["self_left"] | f2["self_right"] | f2["inter_arm"]
    print(f"{'any':<11} agreement {100 * (anyn == anym).mean():6.2f}%")


if __name__ == "__main__":
    main()
