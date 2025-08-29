from __future__ import annotations

import csv
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .generate import Trajectory


def load_csv_trajectories(path: str) -> List[Trajectory]:
    """
    Load trajectories from a CSV with columns: traj_id,index,t,x0,x1,...
    Returns a list of Trajectory(t: [T], x: [T,n]) sorted by index per traj_id.
    """
    groups: Dict[int, List[Tuple[int, float, List[float]]]] = defaultdict(list)
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        # find x* columns in order
        xcols = [c for c in reader.fieldnames if c.startswith("x")]
        xcols.sort(key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)
        for row in reader:
            tid = int(row["traj_id"]) if row.get("traj_id") is not None else 0
            idx = int(row["index"]) if row.get("index") is not None else 0
            t = float(row["t"]) if row.get("t") is not None else float(idx)
            x = [float(row[c]) for c in xcols]
            groups[tid].append((idx, t, x))

    trajs: List[Trajectory] = []
    for tid, seq in groups.items():
        seq.sort(key=lambda r: r[0])
        t = np.array([r[1] for r in seq], dtype=np.float64)
        x = np.array([r[2] for r in seq], dtype=np.float64)
        trajs.append(Trajectory(t=t, x=x))
    return trajs

