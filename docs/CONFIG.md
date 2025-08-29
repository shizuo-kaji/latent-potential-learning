# Configuration Reference

This project is configured via YAML files in `configs/`. Key sections and fields:

## data

- `source` (str): `synthetic` or `csv`.
- `csv_path` (str|null): path to an input CSV (when `source=csv`) with header `traj_id,index,t,x0,x1,...`.
- `system` (str): one of `damped_oscillator`, `double_well`, `lorenz`, `quadratic_grad`, `himmelblau_grad` (used when `source=synthetic`).
- `n` (int): observed state dimension.
- `num_trajectories` (int): number of trajectories to generate.
- `t_max` (float): max time horizon per trajectory.
- `dt_mean`, `dt_std` (float): mean and std for non-uniform sampling intervals.
- `min_points`, `max_points` (int): min/max points per trajectory (variable length).
- `noise_std` (float): Gaussian noise added to states.
- `train_split` (float): fraction of trajectories for training (rest used for validation).
- `seed` (int): RNG seed for reproducibility.

## model

- `latent_dim` (int): latent dimension `m`.
- `hidden_dims` (list[int]): MLP widths for encoder/decoder/potential.
- `activation` (str): one of `relu`, `tanh`, `gelu`, `elu`.

## training

- `batch_size` (int), `lr` (float), `weight_decay` (float), `epochs` (int), `device` (str `auto|cpu|cuda`).
- `loss_weights`
  - `one_step` (float): weight for one-/multi-step rollout error.
  - `recon` (float): weight for reconstruction at the initial step.
- `checkpoint_dir` (str): path to save `best.ckpt`.
- `multi_step_len` (int): if >1, uses windows with this many steps for multi-step rollout loss.
- `integration.substeps` (int): RK4 substeps per `dt` to reduce solver error.
- `time_scale.learn` (bool): learn global scalar `s` in `z' = -s ∇f(z)`.

## visualization

- `num_trajectories` (int): how many trajectories to plot (separate from CSV export).
- `max_points` (int): cap the number of points per plotted trajectory.
- `out_dir` (str): directory for plots and CSV.
- `grid_ncols` (int): columns in the combined trajectory grid image.
- `quiver`
  - `nx`, `ny` (int): quiver grid density along PC1/PC2.
  - `scale` (number or `auto`): arrow scaling passed to Matplotlib. Use `auto` for automatic scaling.
