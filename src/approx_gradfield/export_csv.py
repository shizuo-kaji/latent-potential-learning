from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict

import yaml
import torch

from .data.generate import generate_synthetic


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Export sampled trajectories to CSV")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint to derive config from")
    parser.add_argument("--out", type=str, default="reports/trajectories.csv", help="Output CSV path")
    parser.add_argument("--num-trajectories", type=int, default=None, help="Override number of trajectories")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # If checkpoint is provided, prefer its embedded config
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if "config" in ckpt:
            cfg = ckpt["config"]

    data = cfg["data"]
    n = data["n"]
    num_traj = args.num_trajectories if args.num_trajectories is not None else data["num_trajectories"]
    seed = args.seed if args.seed is not None else data.get("seed", 42)

    trajs = generate_synthetic(
        system=data["system"],
        n=n,
        num_trajectories=num_traj,
        t_max=data["t_max"],
        dt_mean=data["dt_mean"],
        dt_std=data["dt_std"],
        min_points=data["min_points"],
        max_points=data["max_points"],
        noise_std=data.get("noise_std", 0.0),
        seed=seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = ["traj_id", "index", "t"] + [f"x{d}" for d in range(n)]
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for tid, tr in enumerate(trajs):
            T = len(tr.t)
            for i in range(T):
                row = [tid, i, float(tr.t[i])] + [float(v) for v in tr.x[i].tolist()]
                writer.writerow(row)

    print(f"Wrote {sum(len(tr.t) for tr in trajs)} samples from {len(trajs)} trajectories to {out_path}")


if __name__ == "__main__":
    main()

