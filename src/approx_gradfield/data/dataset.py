from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Segment:
    x: np.ndarray  # [n]
    x_next: np.ndarray  # [n]
    dt: float


class SegmentDataset(Dataset):
    def __init__(self, trajectories: List, device: str | None = None):
        segments: List[Segment] = []
        for tr in trajectories:
            x = tr.x
            t = tr.t
            if len(t) < 2:
                continue
            dts = (t[1:] - t[:-1]).astype(np.float32)
            for i in range(len(dts)):
                segments.append(
                    Segment(x=x[i].astype(np.float32), x_next=x[i + 1].astype(np.float32), dt=float(dts[i]))
                )
        self._segments = segments
        self.device = device

    def __len__(self) -> int:
        return len(self._segments)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seg = self._segments[idx]
        x = torch.from_numpy(seg.x)
        x_next = torch.from_numpy(seg.x_next)
        dt = torch.tensor(seg.dt, dtype=torch.float32)
        if self.device:
            x = x.to(self.device)
            x_next = x_next.to(self.device)
            dt = dt.to(self.device)
        return x, x_next, dt


class WindowDataset(Dataset):
    """
    Returns windows of length L from trajectories: (x_seq [L,n], dt_seq [L-1,1]).
    """

    def __init__(self, trajectories: List, window_len: int, device: str | None = None):
        assert window_len >= 2, "window_len must be >= 2"
        self.window_len = int(window_len)
        self.device = device
        samples: List[Tuple[np.ndarray, np.ndarray]] = []
        for tr in trajectories:
            x = tr.x.astype(np.float32)
            t = tr.t.astype(np.float32)
            if len(t) < self.window_len:
                continue
            dts = (t[1:] - t[:-1]).astype(np.float32)
            # build sliding windows
            for i in range(0, len(t) - self.window_len + 1):
                xs = x[i : i + self.window_len]
                dts_w = dts[i : i + self.window_len - 1]
                samples.append((xs, dts_w))
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, dts = self._samples[idx]
        x = torch.from_numpy(xs)  # [L, n]
        dt = torch.from_numpy(dts).view(-1, 1)  # [L-1, 1]
        if self.device:
            x = x.to(self.device)
            dt = dt.to(self.device)
        return x, dt
