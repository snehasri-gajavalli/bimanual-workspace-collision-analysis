"""Evaluate the 12 mounting configurations and compare against the baseline.

Usage::

    python -m bimanual_workspace.experiment --samples 10000 --seeds 5 --out results

All configurations see identical joint samples within a seed (common random
numbers), so differences between layouts are not sampling noise. The reported
improvement is *measured*; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from .arm import Arm
from .collision import BimanualCollisionChecker
from .mounting import all_mountings, baseline
from .workspace import analyze_mounting


def run(samples: int, seeds: int, voxel: float, base_seed: int = 0) -> dict:
    arm = Arm()
    mountings = all_mountings()
    base = baseline()
    per_seed = {m.name: [] for m in mountings}
    for s in range(seeds):
        rng = np.random.default_rng(base_seed + s)
        ql, qr = arm.sample_configs(samples, rng), arm.sample_configs(samples, rng)
        for m in mountings:
            per_seed[m.name].append(analyze_mounting(m, ql, qr, voxel))

    rows = []
    for m in mountings:
        recs = per_seed[m.name]
        base_recs = per_seed[base.name]
        shared = np.array([r["shared_free_voxels"] for r in recs], dtype=float)
        b_shared = np.array([r["shared_free_voxels"] for r in base_recs], dtype=float)
        impr = 100.0 * (shared - b_shared) / b_shared
        rows.append(
            {
                "config": m.name,
                "separation_m": m.separation,
                "toe_in_deg": m.toe_in_deg,
                "is_baseline": m.is_baseline,
                "samples_per_seed": samples,
                "seeds": seeds,
                "collision_rate": float(np.mean([r["collision_rate"] for r in recs])),
                "self_collision_rate": float(np.mean([max(r["self_left_rate"], r["self_right_rate"]) for r in recs])),
                "inter_arm_rate": float(np.mean([r["inter_arm_rate"] for r in recs])),
                "shared_kinematic_voxels": float(np.mean([r["shared_kinematic_voxels"] for r in recs])),
                "shared_free_voxels_mean": float(shared.mean()),
                "shared_free_voxels_std": float(shared.std(ddof=1)) if seeds > 1 else 0.0,
                "improvement_vs_baseline_pct_mean": float(impr.mean()),
                "improvement_vs_baseline_pct_std": float(impr.std(ddof=1)) if seeds > 1 else 0.0,
            }
        )
    best = max((r for r in rows if not r["is_baseline"]), key=lambda r: r["improvement_vs_baseline_pct_mean"])
    return {
        "parameters": {"samples_per_seed": samples, "seeds": seeds, "voxel_m": voxel, "baseline": base.name},
        "rows": rows,
        "best": best,
        "total_joint_configurations": samples * seeds * len(mountings),
    }


def save(result: dict, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
        w.writeheader()
        w.writerows(result["rows"])
    try:
        _plot(result, os.path.join(out, "mounting_comparison.png"))
    except Exception as exc:  # plotting is optional
        print(f"(plot skipped: {exc})")


def _plot(result: dict, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    seps = sorted({r["separation_m"] for r in rows})
    toes = sorted({r["toe_in_deg"] for r in rows})
    grid = np.zeros((len(toes), len(seps)))
    for r in rows:
        grid[toes.index(r["toe_in_deg"]), seps.index(r["separation_m"])] = r["improvement_vs_baseline_pct_mean"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    lim = max(1.0, np.abs(grid).max())
    im = ax.imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    ax.set_xticks(range(len(seps)), [f"{s:.1f}" for s in seps])
    ax.set_yticks(range(len(toes)), [f"{t:.0f}°" for t in toes])
    ax.set_xlabel("Base separation [m]")
    ax.set_ylabel("Base toe-in")
    ax.set_title("Shared collision-free workspace vs. baseline [%]")
    for i in range(len(toes)):
        for j in range(len(seps)):
            ax.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="% change in shared voxels")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dump_samples(config_name: str, samples: int, seed: int, path: str) -> None:
    """Write samples + NumPy collision flags (same schema as the C++ MoveIt sweep output)."""
    arm = Arm()
    m = next(x for x in all_mountings() if x.name == config_name)
    rng = np.random.default_rng(seed)
    ql, qr = arm.sample_configs(samples, rng), arm.sample_configs(samples, rng)
    col = BimanualCollisionChecker(arm, m).check(ql, qr)
    hdr = [f"ql{i}" for i in range(6)] + [f"qr{i}" for i in range(6)] + ["self_left", "self_right", "inter_arm"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for k in range(samples):
            w.writerow([f"{v:.9f}" for v in ql[k]] + [f"{v:.9f}" for v in qr[k]] + [int(col.self_left[k]), int(col.self_right[k]), int(col.inter_arm[k])])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=10000, help="joint configurations per mounting per seed (>= 10000)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--voxel", type=float, default=0.10)
    ap.add_argument("--out", default="results")
    ap.add_argument("--dump-config", help="write samples+flags CSV for this mounting (e.g. sep0.60_toe00) and exit")
    ap.add_argument("--dump-path", default="samples.csv")
    a = ap.parse_args(argv)
    if a.dump_config:
        dump_samples(a.dump_config, a.samples, 0, a.dump_path)
        print(f"wrote {a.dump_path}")
        return
    res = run(a.samples, a.seeds, a.voxel)
    save(res, a.out)
    print(f"{res['total_joint_configurations']:,} joint configurations evaluated across 12 mountings")
    print(f"{'config':<16}{'coll%':>7}{'shared_free':>13}{'vs base %':>12}")
    for r in res["rows"]:
        tag = "  <- baseline" if r["is_baseline"] else ""
        print(f"{r['config']:<16}{100*r['collision_rate']:>7.1f}{r['shared_free_voxels_mean']:>13.1f}{r['improvement_vs_baseline_pct_mean']:>+12.1f}{tag}")
    b = res["best"]
    print(f"best: {b['config']}  {b['improvement_vs_baseline_pct_mean']:+.1f}% ± {b['improvement_vs_baseline_pct_std']:.1f} vs baseline")


if __name__ == "__main__":
    main()
