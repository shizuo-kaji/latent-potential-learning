from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List

import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import csv

from .data.generate import generate_synthetic, Trajectory, SYSTEMS
from .data.io import load_csv_trajectories
from .models.nets import Encoder, Decoder, PotentialNet
from .ode.integrators import LatentGradDynamics


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def load_config(path: str | os.PathLike) -> Dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def split_trajs(trajs, train_split: float, seed: int = 42):
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = np.arange(len(trajs))
    rng.shuffle(idx)
    n_train = int(len(idx) * train_split)
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]
    train = [trajs[i] for i in train_idx]
    test = [trajs[i] for i in test_idx]
    return train, test


def rollout_trajectory(enc, dec, dyn, traj: Trajectory, device: torch.device):
    x = torch.from_numpy(traj.x.astype(np.float32)).to(device)
    t = traj.t.astype(np.float32)
    dts = torch.from_numpy((t[1:] - t[:-1]).astype(np.float32)).view(-1, 1).to(device)
    z = enc(x[0:1])
    zs = [z]
    for dt in dts:
        z = dyn.step(z, dt.view(1, 1))
        zs.append(z)
    zs = torch.cat(zs, dim=0)
    x_hat = dec(zs).detach().cpu().numpy()
    return x_hat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg["training"].get("device", "auto"))

    # Load checkpoint first to get model/data settings used during training
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_cfg = ckpt.get("config", None)
    cfg_model = ckpt_cfg["model"] if ckpt_cfg is not None else cfg["model"]
    cfg_data = ckpt_cfg["data"] if ckpt_cfg is not None else cfg["data"]

    # Build models matching the checkpoint
    n = cfg_data["n"]
    m = cfg_model["latent_dim"]
    hidden = cfg_model["hidden_dims"]
    act = cfg_model.get("activation", "relu")

    enc = Encoder(n, m, hidden, act).to(device)
    dec = Decoder(m, n, hidden, act).to(device)
    pot = PotentialNet(m, hidden, act).to(device)
    # Dynamics with same or higher substeps; restore time scale if present
    substeps = int(cfg.get("training", {}).get("integration", {}).get("substeps", 1))
    log_s_val = float(ckpt.get("time_scale_log_s", 0.0))
    log_s = torch.tensor(log_s_val, device=device)
    dyn = LatentGradDynamics(pot, substeps=substeps, log_s=log_s)

    enc.load_state_dict(ckpt["encoder"])
    dec.load_state_dict(ckpt["decoder"])
    pot.load_state_dict(ckpt["potential"])
    enc.eval(); dec.eval(); pot.eval()

    # Generate or load data for evaluation/visualization
    vis_cfg = cfg["visualization"]
    data_source = cfg_data.get("source", "synthetic")
    if data_source == "csv":
        assert cfg_data.get("csv_path"), "data.csv_path must be set when source=csv"
        all_trajs = load_csv_trajectories(cfg_data["csv_path"])  # use all provided
        # Downselect some trajectories for plotting
        num_vis = int(vis_cfg.get("num_trajectories", 6))
        trajs = all_trajs[:num_vis]
    else:
        trajs = generate_synthetic(
            system=cfg_data["system"],
            n=n,
            num_trajectories=vis_cfg.get("num_trajectories", 6),
            t_max=cfg_data["t_max"],
            dt_mean=cfg_data["dt_mean"],
            dt_std=cfg_data["dt_std"],
            min_points=cfg_data["min_points"],
            max_points=min(cfg_data["max_points"], vis_cfg.get("max_points", 200)),
            noise_std=cfg_data.get("noise_std", 0.0),
            seed=cfg_data.get("seed", 42) + 123,
        )

    out_dir = Path(vis_cfg.get("out_dir", "reports"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export sampled trajectories to CSV
    csv_path = out_dir / "trajectories.csv"
    if data_source == "csv":
        # Copy or re-write from source CSV ensuring header order
        import shutil
        try:
            shutil.copyfile(cfg_data["csv_path"], csv_path)
        except Exception:
            # fallback: re-serialize parsed trajectories
            all_trajs = load_csv_trajectories(cfg_data["csv_path"])  # parsed
            header = ["traj_id", "index", "t"] + [f"x{d}" for d in range(n)]
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for tid, tr in enumerate(all_trajs):
                    for i in range(len(tr.t)):
                        writer.writerow([tid, i, float(tr.t[i])] + [float(v) for v in tr.x[i].tolist()])
    else:
        # synthetic fresh export with data.num_trajectories
        trajs_csv = generate_synthetic(
            system=cfg_data["system"],
            n=n,
            num_trajectories=cfg_data["num_trajectories"],
            t_max=cfg_data["t_max"],
            dt_mean=cfg_data["dt_mean"],
            dt_std=cfg_data["dt_std"],
            min_points=cfg_data["min_points"],
            max_points=cfg_data["max_points"],
            noise_std=cfg_data.get("noise_std", 0.0),
            seed=cfg_data.get("seed", 42) + 456,
        )
        header = ["traj_id", "index", "t"] + [f"x{d}" for d in range(n)]
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for tid, tr in enumerate(trajs_csv):
                for i in range(len(tr.t)):
                    writer.writerow([tid, i, float(tr.t[i])] + [float(v) for v in tr.x[i].tolist()])

    # Single grid figure of all trajectories (each subplot = one trajectory; lines = dimensions true/pred)
    ncols = int(vis_cfg.get("grid_ncols", 3))
    n_traj = len(trajs)
    nrows = (n_traj + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.0 * nrows), sharex=False)
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = np.array([[ax] for ax in axes])
    axes_flat = axes.ravel()

    for i, tr in enumerate(trajs):
        ax = axes_flat[i]
        x_hat = rollout_trajectory(enc, dec, dyn, tr, device)
        x_true = tr.x
        t = tr.t
        for d in range(x_true.shape[1]):
            ax.plot(t, x_true[:, d], lw=1.8, label=f"x{d} true" if i == 0 else None)
            ax.plot(t, x_hat[:, d], lw=1.0, ls="--", label=f"x{d} pred" if i == 0 else None)
        ax.set_title(f"traj {i}")
        ax.grid(True, alpha=0.3)
        if i % ncols == 0:
            ax.set_ylabel("x")
        ax.set_xlabel("t")
    # Turn off any unused subplots
    for j in range(n_traj, len(axes_flat)):
        axes_flat[j].axis("off")
    # Single legend
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "trajectories_grid.png", dpi=150)
    plt.close(fig)

    print(f"Saved {len(trajs)} trajectory plots to {out_dir}")

    # Quiver plot overlay: project to 2D (PCA if n>2)
    try:
        system = cfg_data["system"]
        # True field only if known synthetic system
        f_true = SYSTEMS[system]() if (data_source != "csv" and system in SYSTEMS) else None
        # PCA basis from visualization trajectories (stable)
        X_vis = np.concatenate([tr.x for tr in trajs], axis=0)  # [M, n]
        mu = X_vis.mean(axis=0)
        Xc_vis = X_vis - mu
        U, S, Vt = np.linalg.svd(Xc_vis, full_matrices=False)
        W = Vt.T[:, :2]
        n_eff = W.shape[0]
        mu_eff = mu[:n_eff]
        # Reconstruct the training/validation split used in training and project onto same PCA
        data_source = cfg_data.get("source", "synthetic")
        if data_source == "csv":
            assert cfg_data.get("csv_path"), "data.csv_path must be set when source=csv"
            all_trajs = load_csv_trajectories(cfg_data["csv_path"])  # use provided CSV dataset
        else:
            all_trajs = generate_synthetic(
                system=cfg_data["system"],
                n=n,
                num_trajectories=cfg_data["num_trajectories"],
                t_max=cfg_data["t_max"],
                dt_mean=cfg_data["dt_mean"],
                dt_std=cfg_data["dt_std"],
                min_points=cfg_data["min_points"],
                max_points=cfg_data["max_points"],
                noise_std=cfg_data.get("noise_std", 0.0),
                seed=cfg_data.get("seed", 42),
            )
        train_trajs, val_trajs = split_trajs(all_trajs, cfg_data.get("train_split", 0.8), seed=cfg_data.get("seed", 42))
        X_train = np.concatenate([tr.x for tr in train_trajs], axis=0) if train_trajs else np.zeros((0, n), dtype=np.float64)
        X_val = np.concatenate([tr.x for tr in val_trajs], axis=0) if val_trajs else np.zeros((0, n), dtype=np.float64)
        Xp_train = (X_train[:, :n_eff] - mu_eff) @ W if X_train.size else np.zeros((0, 2), dtype=np.float64)
        Xp_val = (X_val[:, :n_eff] - mu_eff) @ W if X_val.size else np.zeros((0, 2), dtype=np.float64)
        # Define grid in PCA plane
        Xp_ref = np.concatenate([Xp_train, Xp_val], axis=0)
        x_min, x_max = np.percentile(Xp_ref[:, 0], [5, 95])
        y_min, y_max = np.percentile(Xp_ref[:, 1], [5, 95])
        # add small margins
        dx = 0.05 * (x_max - x_min + 1e-6)
        dy = 0.05 * (y_max - y_min + 1e-6)
        x_min -= dx; x_max += dx; y_min -= dy; y_max += dy
        qcfg = vis_cfg.get("quiver", {}) if isinstance(vis_cfg, dict) else {}
        nx = int(qcfg.get("nx", 25))
        ny = int(qcfg.get("ny", 25))
        nx = max(5, nx); ny = max(5, ny)
        gx = np.linspace(x_min, x_max, nx)
        gy = np.linspace(y_min, y_max, ny)
        GX, GY = np.meshgrid(gx, gy)
        G = np.stack([GX.ravel(), GY.ravel()], axis=-1)  # [N,2]
        # Map to observed space along PCA subspace
        Xg = mu_eff + G @ W.T  # [N, n_eff]
        # If original n > n_eff, pad back with zeros to evaluate f_true in full space
        if n > n_eff:
            pad = np.zeros((Xg.shape[0], n - n_eff), dtype=Xg.dtype)
            Xg = np.concatenate([Xg, pad], axis=1)
        # True vector field (evaluated at t=0)
        V_true = f_true(0.0, Xg) if f_true is not None else None
        # Predicted vector field via small dt finite difference
        # Choose eps: for CSV input, derive from median dt of available trajectories; else use dt_mean
        eps = float(cfg_data.get("dt_mean", 0.05))
        if data_source == "csv" or eps <= 1e-9:
            # derive from visualization trajectories' dt if available
            dts_all = []
            for tr in trajs:
                if len(tr.t) > 1:
                    d = np.diff(tr.t)
                    d = d[d > 0]
                    if d.size:
                        dts_all.append(np.median(d))
            if dts_all:
                eps = float(np.median(dts_all))
            else:
                eps = 0.05
        eps = float(max(1e-3, eps))
        with torch.no_grad():
            Xt = torch.from_numpy(Xg.astype(np.float32)).to(device)
            Z = enc(Xt)
        dt_tensor = torch.full((Z.shape[0], 1), eps, dtype=Z.dtype, device=Z.device)
        Z_next = dyn.step(Z, dt_tensor)
        X_next = dec(Z_next).detach().cpu().numpy()
        V_pred = (X_next - Xg) / eps
        # sanitize any NaN/Inf to avoid plotting warnings
        V_pred = np.nan_to_num(V_pred, nan=0.0, posinf=0.0, neginf=0.0)
        # Project vectors to PCA plane
        Vt2 = (V_true @ W) if V_true is not None else None  # [N,2]
        Vp2 = V_pred @ W  # [N,2]
        # Plot samples and quivers
        fig, ax = plt.subplots(figsize=(6, 5))
        # scatter training and validation points (subsampled for clarity)
        def subsample_points(Xp, max_samples=3000, seed=0):
            if Xp.shape[0] <= max_samples:
                return Xp
            rng = np.random.default_rng(seed)
            idx = rng.choice(np.arange(Xp.shape[0]), size=max_samples, replace=False)
            return Xp[idx]
        Xp_train_s = subsample_points(Xp_train, 3000, 0)
        Xp_val_s = subsample_points(Xp_val, 2000, 1)
        if Xp_train_s.size:
            ax.scatter(Xp_train_s[:, 0], Xp_train_s[:, 1], s=6, c='tab:green', alpha=0.25, label='train samples', zorder=1)
        if Xp_val_s.size:
            ax.scatter(Xp_val_s[:, 0], Xp_val_s[:, 1], s=6, c='tab:red', alpha=0.30, label='val samples', zorder=1)
        qscale = qcfg.get("scale", 1.0)
        if isinstance(qscale, str) and qscale.lower() == "auto":
            qscale = None
        if Vt2 is not None:
            ax.quiver(G[:, 0], G[:, 1], Vt2[:, 0], Vt2[:, 1], color="tab:blue", alpha=0.5, angles='xy', scale_units='xy', scale=qscale, label="true")
        ax.quiver(G[:, 0], G[:, 1], Vp2[:, 0], Vp2[:, 1], color="tab:orange", alpha=0.7, angles='xy', scale_units='xy', scale=qscale, label="pred")
        ax.set_title(f"Vector field (PCA plane) — {system}")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_aspect('equal', 'box')
        ax.grid(True, alpha=0.3)
        # Build a legend using proxy artists
        from matplotlib.lines import Line2D
        legend_handles = []
        if Xp_train_s.size:
            legend_handles.append(Line2D([0], [0], color='tab:green', marker='o', linestyle='None', markersize=6, alpha=0.5, label='train samples'))
        if Xp_val_s.size:
            legend_handles.append(Line2D([0], [0], color='tab:red', marker='o', linestyle='None', markersize=6, alpha=0.6, label='val samples'))
        if Vt2 is not None:
            legend_handles.append(Line2D([0], [0], color='tab:blue', lw=2, label='true'))
        legend_handles.append(Line2D([0], [0], color='tab:orange', lw=2, label='pred'))
        ax.legend(handles=legend_handles)
        fig.tight_layout()
        fig.savefig(out_dir / f"quiver_{system}.png", dpi=150)
        plt.close(fig)
        print(f"Saved quiver plot to {out_dir / ('quiver_' + system + '.png')}")
    except Exception as e:
        print(f"Could not generate quiver plot: {e}")

    # Quantitative check: field approximation error on sampled points
    try:
        system = cfg_data["system"]
        if data_source != "csv" and system in SYSTEMS:
            f_true = SYSTEMS[system]()
            X = np.concatenate([tr.x for tr in trajs], axis=0).astype(np.float32)
            with torch.no_grad():
                Xt = torch.from_numpy(X).to(device)
                Z = enc(Xt)
            eps = float(cfg_data.get("dt_mean", 0.05))
            dt_tensor = torch.full((Z.shape[0], 1), eps, dtype=Z.dtype, device=Z.device)
            Z_next = dyn.step(Z, dt_tensor)
            X_next = dec(Z_next).detach().cpu().numpy()
            V_pred = (X_next - X) / eps
            V_true = f_true(0.0, X.astype(np.float64)).astype(np.float32)
            mse = float(np.mean((V_pred - V_true) ** 2))
            denom = float(np.mean(V_true ** 2) + 1e-12)
            rel_mse = mse / denom
            print(f"Vector field MSE: {mse:.6e}, relative: {rel_mse:.6e}")
    except Exception as e:
        print(f"Could not compute quantitative field error: {e}")


if __name__ == "__main__":
    main()
