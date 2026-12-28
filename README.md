# Dynamics modelling by a gradient field in a latent space

> **Interactive Web Demo:** [https://shizuo-kaji.github.io/latent-potential-learning/](https://shizuo-kaji.github.io/latent-potential-learning/)  
> Zero-build client-side visualization (EN / 日本語) of 2D latent potentials $f(z)$, normalized gradient fields $-\nabla f(z)$, RK4 trajectories, nonlinear observation embeddings $D(z) \in \mathbb{R}^3$, monotone energy decay $f(z(t))$, and local CSV trajectory overlays.

This project learns an encoder `E: R^n -> R^m`, a decoder `D: R^m -> R^n`, and a scalar potential `f: R^m -> R` so that observed dynamics in `R^n` are approximated by a latent gradient flow `z' = -∇f(z)`.

![Commutative diagram of encoder E, latent gradient flow Psi_dt, decoder D, and monotone energy decay](docs/assets/scheme.svg)

## Features

- Synthetic ODE generator with non-uniform sampling and variable-length trajectories.
- Differentiable RK4 integrator in PyTorch (no external ODE deps).
- Latent gradient dynamics with a learnable time scale `z' = -s ∇f(z)` and RK4 substeps per `dt` for stability.
- Joint training with multi-step rollout loss (+ optional reconstruction) and validation tracking.
- Evaluation and visualization:
  - Multi-trajectory timeseries and an auto-generated grid image.
  - PCA-plane quiver plots of true vs learned fields with train (green) and validation (red) samples overlaid.
  - Quiver density and arrow scaling configurable from YAML.
- CSV export of sampled trajectories for external analysis.

## Quickstart

1) Install

```
pip install -r requirements.txt
```

2) Train

```
python -m src.approx_gradfield.train --config configs/default.yaml
```

3) Evaluate & visualize

```
python -m src.approx_gradfield.eval --config configs/default.yaml --checkpoint runs/latest/best.ckpt
```

Artifacts are saved under `runs/` (checkpoints) and `reports/` (figures, CSV).

## Concept: Commutative Diagram

We model a general observed dynamics on `R^n` by a gradient flow in a latent space `R^m`.

- Encoder `E: R^n → R^m`
- Latent gradient flow `Ψ_Δt: z ↦ z + Δt · (−∇f(z))` (integrated with RK4 and optional time scale `s`)
- Decoder `D: R^m → R^n`

The one-step consistency objective enforces the following diagram to (approximately) commute for each time step `Δt`:

```
        x_t  ── Φ_Δt ──▶  x_{t+Δt}
         │                 ▲
       E │                 │ D
         ▼                 │
        z_t  ─ Ψ_Δt ──▶   z_{t+Δt}
```

Equivalently, we minimize the discrepancy

```
  D( Ψ_Δt( E(x_t) ) )  ≈  Φ_Δt(x_t)  ≈  x_{t+Δt}
```

with a loss of the form

```
  L = λ_one_step · || x_{t+Δt} − D( Ψ_Δt( E(x_t) ) ) ||^2
    + λ_recon   · || x_t − D( E(x_t) ) ||^2
```

Multi-step training averages the one-step loss over short rollouts `t → t+Δt → … → t+kΔt`. This encourages long-horizon consistency while keeping gradients stable. The latent vector field is always a gradient, `z' = −∇f(z)` (optionally scaled by a learnable scalar `s`), so the learned dynamics in latent space are conservative by construction.

## Estimating One Step from Sparse Samples

The data consist of sampled trajectories with possibly non‑uniform and sparse timestamps:

- For each trajectory we have pairs `(x_i, t_i)` with varying intervals `Δt_i = t_{i+1} − t_i`.
- We form training segments `(x_i, x_{i+1}, Δt_i)` (or short windows for multi‑step loss).

One‑step prediction for a segment uses the per‑pair time gap `Δt_i`:

- Encode: `z_i = E(x_i)`.
- Integrate latent dynamics for `Δt_i` using RK4 with substeps `K` (config: `training.integration.substeps`). Step size is `h = Δt_i / K`.
- Vector field: `z' = −s ∇f(z)` with learnable global scale `s` (config: `training.time_scale.learn`).
- Decode: `x̂_{i+1} = D(ẑ_{i+1})`.
- Loss: compare `x̂_{i+1}` to the observed `x_{i+1}`. Optionally add reconstruction `||x_i − D(E(x_i))||²`.

Multi‑step training (config: `training.multi_step_len > 1`) rolls forward across the window’s sequence of irregular `Δt_i` and averages the step errors, which improves long‑horizon consistency under sparse sampling.

Practical notes for sparse/non‑uniform data:

- Use higher RK4 substeps for larger `Δt` to reduce integration error.
- The learnable time scale `s` absorbs unit mismatches and average step size differences.
- In CSV mode, `Δt_i` are read from the `t` column per trajectory. If `t` is an index, `Δt_i ≈ 1`.
- Evaluation quiver plots estimate the observed vector field via a small finite difference `ε` chosen from the median positive `Δt` in the plotted data.

### Per‑segment flow (one step)

```
  (x_i, Δt_i)
      │
      ▼
   E: R^n → R^m           encode
      │
      ▼
     z_i  ── RK4 over Δt_i with K substeps (h = Δt_i / K) ──▶  ẑ_{i+1}
            using latent field ẋ = − s · ∇f(z)
      │
      ▼
   D: R^m → R^n           decode
      │
      ▼
   x̂_{i+1}  and loss  || x_{i+1} − x̂_{i+1} ||²  +  λ_recon · || x_i − D(E(x_i)) ||²
```

For multi‑step windows `(x_i, x_{i+1}, …, x_{i+L−1})` with irregular gaps `Δt_i, …, Δt_{i+L−2}`, the same procedure is applied sequentially and the step losses are averaged.

## Example systems

- `damped_oscillator` (2D)
- `double_well` (2D gradient system)
- `lorenz` (3D chaotic)
- `quadratic_grad` (nD gradient; diagonal quadratic potential)
- `himmelblau_grad` (2D gradient; multi-well landscape)

Switch the system via `data.system` in a config. Example configs: `configs/default.yaml`, `configs/grad_quadratic.yaml`, `configs/grad_himmelblau.yaml`.

## CSV input/output

You can train/evaluate from existing `trajectories.csv` files (same schema as we export) by setting:

```
data:
  source: csv
  csv_path: path/to/trajectories.csv
  n: <observed-dim>
```

The evaluation step always writes a CSV containing `traj_id,index,t,x*` to `reports/trajectories.csv`. The number of distinct `traj_id` is controlled by `data.num_trajectories` when using synthetic data; for CSV input, the source file is copied.

Standalone exporter (optional):

```
python -m src.approx_gradfield.export_csv --config <cfg> --checkpoint <ckpt> --out reports/trajectories.csv
```

## Configuration

See `configs/*.yaml` and the reference in `docs/CONFIG.md`:

- Data: system, dimensions, counts, sampling stats, splits.
- Model: latent dim, hidden sizes, activation.
- Training: batch size, LR/WD, epochs, loss weights, multi-step length, RK4 substeps, learnable time scale.
- Visualization: number of trajectories, grid columns, quiver density (`nx, ny`) and scaling (`scale`).

## Tips

- Increase `model.hidden_dims` and `training.epochs` for harder systems (e.g., Lorenz, multi-well potentials).
- Use higher `training.integration.substeps` for larger/irregular `dt`.
- For multi-dimensional observed states (`n>2`), plots use PCA projection to 2D.

## License

Released under the [MIT License](LICENSE).

## Acknowledgments

Portions of the interactive web demo under `docs/`, its schematic diagram, and repository documentation were prepared with AI coding assistance and reviewed numerically and structurally before publication.
