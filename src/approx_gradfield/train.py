from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data.generate import generate_synthetic
from .data.io import load_csv_trajectories
from .data.dataset import SegmentDataset, WindowDataset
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
    rng = np.random.default_rng(seed)
    idx = np.arange(len(trajs))
    rng.shuffle(idx)
    n_train = int(len(idx) * train_split)
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]
    train = [trajs[i] for i in train_idx]
    test = [trajs[i] for i in test_idx]
    return train, test


def train(config: Dict):
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    device = resolve_device(train_cfg.get("device", "auto"))

    # Generate or load data
    if data_cfg.get("source", "synthetic") == "csv":
        assert data_cfg.get("csv_path"), "data.csv_path must be set when source=csv"
        trajs = load_csv_trajectories(data_cfg["csv_path"])
        # optionally enforce observed dimension n by slicing/padding
        n_obs = data_cfg["n"]
        for tr in trajs:
            if tr.x.shape[1] > n_obs:
                tr.x = tr.x[:, :n_obs]
            elif tr.x.shape[1] < n_obs:
                pad = np.zeros((tr.x.shape[0], n_obs - tr.x.shape[1]), dtype=tr.x.dtype)
                tr.x = np.concatenate([tr.x, pad], axis=1)
    else:
        trajs = generate_synthetic(
            system=data_cfg["system"],
            n=data_cfg["n"],
            num_trajectories=data_cfg["num_trajectories"],
            t_max=data_cfg["t_max"],
            dt_mean=data_cfg["dt_mean"],
            dt_std=data_cfg["dt_std"],
            min_points=data_cfg["min_points"],
            max_points=data_cfg["max_points"],
            noise_std=data_cfg.get("noise_std", 0.0),
            seed=data_cfg.get("seed", 42),
        )

    train_trajs, test_trajs = split_trajs(trajs, data_cfg.get("train_split", 0.8), seed=data_cfg.get("seed", 42))
    multi_L = int(train_cfg.get("multi_step_len", 1))
    if multi_L and multi_L > 1:
        train_set = WindowDataset(train_trajs, window_len=multi_L)
        test_set = WindowDataset(test_trajs, window_len=multi_L)
        loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=False)
        test_loader = DataLoader(test_set, batch_size=train_cfg["batch_size"], shuffle=False, drop_last=False)
    else:
        train_set = SegmentDataset(train_trajs)
        test_set = SegmentDataset(test_trajs)
        loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=False)
        test_loader = DataLoader(test_set, batch_size=train_cfg["batch_size"], shuffle=False, drop_last=False)

    n = data_cfg["n"]
    m = model_cfg["latent_dim"]
    hidden = model_cfg["hidden_dims"]
    act = model_cfg.get("activation", "relu")

    encoder = Encoder(n=n, m=m, hidden=hidden, activation=act).to(device)
    decoder = Decoder(m=m, n=n, hidden=hidden, activation=act).to(device)
    potential = PotentialNet(m=m, hidden=hidden, activation=act).to(device)
    # Dynamics with substeps and (optional) learnable time scale
    substeps = int(train_cfg.get("integration", {}).get("substeps", 1))
    learn_time_scale = bool(train_cfg.get("time_scale", {}).get("learn", False))
    if learn_time_scale:
        log_s = torch.nn.Parameter(torch.tensor(0.0, device=device))
    else:
        log_s = torch.tensor(0.0, device=device)
    dyn = LatentGradDynamics(potential, substeps=substeps, log_s=log_s)

    params = list(encoder.parameters()) + list(decoder.parameters()) + list(potential.parameters())
    if isinstance(log_s, torch.nn.Parameter):
        params += [log_s]
    optim = torch.optim.NAdam(params, lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))

    loss_weights = train_cfg.get("loss_weights", {"one_step": 1.0, "recon": 0.1})
    mse = nn.MSELoss()

    Path(train_cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_ckpt = os.path.join(train_cfg["checkpoint_dir"], "best.ckpt")

    for epoch in range(1, train_cfg["epochs"] + 1):
        encoder.train(); decoder.train(); potential.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch}")
        total = 0.0
        for batch in pbar:
            if multi_L and multi_L > 1:
                # batch: x_seq [B,L,n], dt_seq [B,L-1,1]
                x_seq, dt_seq = batch
                x_seq = x_seq.to(device)
                dt_seq = dt_seq.to(device)
                B, L, n_dim = x_seq.shape
                z = encoder(x_seq[:, 0])
                loss_ms = 0.0
                z_curr = z
                for j in range(L - 1):
                    dtj = dt_seq[:, j].view(B, 1)
                    z_next_hat = dyn.step(z_curr, dtj)
                    x_next_hat = decoder(z_next_hat)
                    loss_ms = loss_ms + mse(x_next_hat, x_seq[:, j + 1])
                    z_curr = z_next_hat
                loss_ms = loss_ms / (L - 1)
                # reconstruction at t0
                loss_rec = mse(decoder(z), x_seq[:, 0])
                loss = loss_weights.get("one_step", 1.0) * loss_ms + loss_weights.get("recon", 0.0) * loss_rec
            else:
                x, x_next, dt = batch
                x = x.to(device)
                x_next = x_next.to(device)
                dt = dt.to(device).view(-1, 1)
                z = encoder(x)
                z_next_hat = dyn.step(z, dt)
                x_next_hat = decoder(z_next_hat)
                loss_one_step = mse(x_next_hat, x_next)
                x_rec = decoder(z)
                loss_rec = mse(x_rec, x)
                loss = loss_weights.get("one_step", 1.0) * loss_one_step + loss_weights.get("recon", 0.0) * loss_rec

            optim.zero_grad()
            loss.backward()
            optim.step()

            batch_size = x_seq.shape[0] if (multi_L and multi_L > 1) else x.shape[0]
            total += float(loss.item()) * batch_size
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # validation one-step loss
        encoder.eval(); decoder.eval(); potential.eval()
        with torch.no_grad():
            val_loss = 0.0
            count = 0
            if multi_L and multi_L > 1:
                for x_seq, dt_seq in test_loader:
                    x_seq = x_seq.to(device)
                    dt_seq = dt_seq.to(device)
                    B, L, _ = x_seq.shape
                    z = encoder(x_seq[:, 0])
                    z_curr = z
                    ls = 0.0
                    for j in range(L - 1):
                        dtj = dt_seq[:, j].view(B, 1)
                        z_next_hat = dyn.step(z_curr, dtj)
                        x_next_hat = decoder(z_next_hat)
                        ls += float(mse(x_next_hat, x_seq[:, j + 1]).item()) * B
                        z_curr = z_next_hat
                    val_loss += ls / (L - 1)
                    count += B
            else:
                for x, x_next, dt in test_loader:
                    x = x.to(device)
                    x_next = x_next.to(device)
                    dt = dt.to(device).view(-1, 1)
                    z = encoder(x)
                    z_next_hat = dyn.step(z, dt)
                    x_next_hat = decoder(z_next_hat)
                    val_loss += float(mse(x_next_hat, x_next).item()) * x.shape[0]
                    count += x.shape[0]
            val_loss /= max(1, count)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "potential": potential.state_dict(),
                "config": config,
                "val_one_step_mse": best_val,
                "time_scale_log_s": float(log_s.detach().cpu()) if isinstance(log_s, torch.Tensor) else 0.0,
            }, best_ckpt)

        print(f"Epoch {epoch}: train_loss={total/len(train_set):.6f} val_one_step_mse={val_loss:.6f}")

    print(f"Training complete. Best val one-step MSE: {best_val:.6f}. Saved to {best_ckpt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
