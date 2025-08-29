from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


Array = np.ndarray


def rk4_step_numpy(f: Callable[[float, Array], Array], t: float, x: Array, dt: float) -> Array:
    k1 = f(t, x)
    k2 = f(t + 0.5 * dt, x + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, x + 0.5 * dt * k2)
    k4 = f(t + dt, x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _damped_oscillator(a: float = 0.1, w0: float = 1.0) -> Callable[[float, Array], Array]:
    # x = [q, p]; dq/dt = p, dp/dt = -w0^2 q - a p
    def f(t: float, x: Array) -> Array:
        q, p = x[..., 0], x[..., 1]
        dq = p
        dp = - (w0 ** 2) * q - a * p
        return np.stack([dq, dp], axis=-1)

    return f


def _double_well(alpha: float = 1.0, beta: float = 1.0, gamma: float = 0.1) -> Callable[[float, Array], Array]:
    # 2D gradient flow in R^2 with potential V(q1,q2)= (q1^4/4 - q1^2/2) + alpha*q2^2/2; add small damping on q2
    def f(t: float, x: Array) -> Array:
        q1, q2 = x[..., 0], x[..., 1]
        dq1 = - (q1 ** 3 - q1)
        dq2 = - alpha * q2 - gamma * q2
        return np.stack([dq1, dq2], axis=-1)

    return f


def _lorenz(sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> Callable[[float, Array], Array]:
    def f(t: float, x: Array) -> Array:
        x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
        dx1 = sigma * (x2 - x1)
        dx2 = x1 * (rho - x3) - x2
        dx3 = x1 * x2 - beta * x3
        return np.stack([dx1, dx2, dx3], axis=-1)

    return f


SYSTEMS: Dict[str, Callable[[], Callable[[float, Array], Array]]] = {
    "damped_oscillator": _damped_oscillator,
    "double_well": _double_well,
    "lorenz": _lorenz,
}


def _quadratic_grad() -> Callable[[float, Array], Array]:
    # Gradient flow of V(x) = 0.5 * sum_i lambda_i * x_i^2 with lambda_i = 1+i/2
    # x' = -∇V(x) = -Lambda x, SPD diagonal Lambda
    def f(t: float, x: Array) -> Array:
        n = x.shape[-1]
        lam = np.linspace(1.0, 1.0 + 0.5 * (n - 1), n, dtype=np.float64)
        return -x * lam
    return f

SYSTEMS["quadratic_grad"] = _quadratic_grad


def _himmelblau_grad() -> Callable[[float, Array], Array]:
    # Gradient flow of Himmelblau's function (2D):
    # V(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2
    # x' = -∇V(x,y)
    def f(t: float, x: Array) -> Array:
        if x.shape[-1] < 2:
            raise ValueError("himmelblau_grad requires n >= 2 (uses first two dims)")
        x1 = x[..., 0]
        y1 = x[..., 1]
        a = x1 * x1 + y1 - 11.0
        b = x1 + y1 * y1 - 7.0
        dVdx = 4.0 * x1 * a + 2.0 * b
        dVdy = 2.0 * a + 4.0 * y1 * b
        vx = -dVdx
        vy = -dVdy
        out = np.stack([vx, vy], axis=-1)
        # clip vector magnitude to avoid numerical blow-up during synthetic integration
        gmax = 50.0
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        scale = np.minimum(1.0, gmax / (norms + 1e-9))
        out = out * scale
        # If n>2, pad remaining dims with zeros (no dynamics there)
        n = x.shape[-1]
        if n > 2:
            pad = np.zeros(x.shape[:-1] + (n - 2,), dtype=out.dtype)
            out = np.concatenate([out, pad], axis=-1)
        return out

    return f

SYSTEMS["himmelblau_grad"] = _himmelblau_grad


@dataclass
class Trajectory:
    t: Array  # shape [T]
    x: Array  # shape [T, n]


def generate_synthetic(
    system: str,
    n: int,
    num_trajectories: int,
    t_max: float,
    dt_mean: float,
    dt_std: float,
    min_points: int,
    max_points: int,
    noise_std: float = 0.0,
    seed: int | None = 42,
) -> List[Trajectory]:
    assert system in SYSTEMS, f"Unknown system: {system}"
    if seed is not None:
        np.random.seed(seed)

    f = SYSTEMS[system]()

    trajs: List[Trajectory] = []
    for _ in range(num_trajectories):
        T = int(np.random.randint(low=min_points, high=max_points + 1))
        t = [0.0]
        # Non-uniform dts, ensure positive and cumulative <= t_max
        while len(t) < T:
            dt = np.random.normal(loc=dt_mean, scale=dt_std)
            dt = max(1e-3, float(dt))
            nt = t[-1] + dt
            if nt > t_max:
                break
            t.append(nt)
        t = np.array(t, dtype=np.float64)
        T = len(t)

        # Random initial condition
        x0 = np.random.uniform(low=-2.0, high=2.0, size=(n,))
        x = np.zeros((T, n), dtype=np.float64)
        x[0] = x0
        for i in range(T - 1):
            dt = float(t[i + 1] - t[i])
            x[i + 1] = rk4_step_numpy(f, t[i], x[i], dt)

        if noise_std > 0:
            x = x + noise_std * np.random.randn(*x.shape)

        trajs.append(Trajectory(t=t, x=x))

    return trajs
