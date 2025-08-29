from __future__ import annotations

from typing import Callable

import torch


def rk4_step_torch(f: Callable[[torch.Tensor], torch.Tensor], z: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    # f: z -> dz/dt; supports batched z [B,m] or [m]
    k1 = f(z)
    k2 = f(z + 0.5 * dt * k1)
    k3 = f(z + 0.5 * dt * k2)
    k4 = f(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class LatentGradDynamics:
    def __init__(self, potential_net: torch.nn.Module, substeps: int = 1, log_s: torch.nn.Parameter | torch.Tensor | None = None):
        self.potential = potential_net
        self.substeps = max(1, int(substeps))
        # log_s may be a nn.Parameter (learnable) or a plain tensor (fixed)
        if log_s is None:
            log_s = torch.tensor(0.0)
        self.log_s = log_s

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, m]; compute -∇f(z). Works even under torch.no_grad().
        with torch.enable_grad():
            z = z.requires_grad_(True)
            fz = self.potential(z).sum()  # scalar for autograd
            (grad_z,) = torch.autograd.grad(fz, z, create_graph=True)
            v = -grad_z
        return v

    def step(self, z: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # Effective dt scaled by exp(log_s)
        dt_eff = dt * torch.exp(self.log_s)
        if self.substeps <= 1:
            return rk4_step_torch(self.vector_field, z, dt_eff)
        h = dt_eff / float(self.substeps)
        z_next = z
        for _ in range(self.substeps):
            z_next = rk4_step_torch(self.vector_field, z_next, h)
        return z_next
