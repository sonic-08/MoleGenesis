"""Phase 3: Predictor diagnostics, improved descriptor-aware GNN, classical baselines, and champion selection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from molgenesis.artifacts import atomic_torch_save, atomic_write_json, atomic_write_text
from molgenesis.chemistry import DESCRIPTOR_NAMES, compute_descriptors
from molgenesis.features import featurize_smiles_list
from molgenesis.gnn import EdgeConditionedMPNNLayer, TargetScaler
from molgenesis.graph import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    BatchedGraph,
    MolGraph,
    collate_mol_graphs,
    smiles_to_graph,
)
from molgenesis.uncertainty import compute_domain_similarities


def compute_extended_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R2, Pearson, Spearman, and bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = int(len(yt))
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "pearson_r": None, "spearman_rho": None}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if n >= 2 and np.std(yt) > 1e-12 else None
    pr = float(pearsonr(yt, yp)[0]) if n >= 3 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else None
    sr = float(spearmanr(yt, yp)[0]) if n >= 3 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else None

    out: dict[str, Any] = {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pr,
        "spearman_rho": sr,
    }
    if n >= 10 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        maes, rmses = [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            maes.append(mean_absolute_error(yt[idx], yp[idx]))
            rmses.append(np.sqrt(mean_squared_error(yt[idx], yp[idx])))
        out["mae_ci95"] = [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))]
        out["rmse_ci95"] = [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))]
    return out


class Phase2GNN(nn.Module):
    """Improved compact MPNN with sum+mean readout and optional standardized descriptors."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        edge_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 96,
        message_steps: int = 3,
        dropout: float = 0.1,
        pooling: str = "mean_sum",
        desc_dim: int = 0,
    ) -> None:
        super().__init__()
        self.atom_dim = int(atom_dim)
        self.edge_dim = int(edge_dim)
        self.hidden_dim = int(hidden_dim)
        self.message_steps = int(message_steps)
        self.dropout = float(dropout)
        self.pooling = str(pooling)
        self.desc_dim = int(desc_dim)

        self.atom_proj = nn.Sequential(
            nn.Linear(self.atom_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [
                EdgeConditionedMPNNLayer(self.hidden_dim, self.edge_dim, dropout=self.dropout)
                for _ in range(self.message_steps)
            ]
        )

        readout_dim = self.hidden_dim * 2 if self.pooling == "mean_sum" else self.hidden_dim
        if self.desc_dim > 0:
            desc_hidden = max(16, self.hidden_dim // 2)
            self.desc_mlp = nn.Sequential(
                nn.Linear(self.desc_dim, desc_hidden),
                nn.LayerNorm(desc_hidden),
                nn.SiLU(),
            )
            head_in = readout_dim + desc_hidden
        else:
            self.desc_mlp = None
            head_in = readout_dim

        self.head = nn.Sequential(
            nn.Linear(head_in, max(32, self.hidden_dim // 2)),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(max(32, self.hidden_dim // 2), 1),
        )

    def forward(
        self,
        batch_graph: BatchedGraph,
        desc_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.atom_proj(batch_graph.x)
        for layer in self.layers:
            h = layer(h, batch_graph.edge_index, batch_graph.edge_attr)

        summed = torch.zeros((batch_graph.num_graphs, h.size(-1)), dtype=h.dtype, device=h.device)
        summed.index_add_(0, batch_graph.batch, h)
        counts = torch.zeros((batch_graph.num_graphs, 1), dtype=h.dtype, device=h.device)
        ones = torch.ones((h.size(0), 1), dtype=h.dtype, device=h.device)
        counts.index_add_(0, batch_graph.batch, ones)
        mean_pool = summed / counts.clamp(min=1.0)

        if self.pooling == "mean_sum":
            # Scale sum pooling by 0.1 to keep feature magnitude comparable to mean_pool
            graph_feat = torch.cat([mean_pool, summed * 0.1], dim=-1)
        else:
            graph_feat = mean_pool

        if self.desc_mlp is not None:
            if desc_tensor is None:
                raise ValueError("desc_tensor required when Phase2GNN desc_dim > 0")
            graph_feat = torch.cat([graph_feat, self.desc_mlp(desc_tensor)], dim=-1)

        return self.head(graph_feat)


def _compute_desc_matrix(smiles_list: list[str]) -> np.ndarray:
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in descriptor extraction: {smi!r}")
        d = compute_descriptors(mol)
        rows.append([d[name] for name in DESCRIPTOR_NAMES])
    return np.asarray(rows, dtype=np.float32)


@torch.no_grad()
def predict_phase2_gnn(
    model: Phase2GNN,
    target_scaler: TargetScaler,
    graphs: list[MolGraph],
    desc_scaled: np.ndarray | None,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(graphs), batch_size):
        bg = collate_mol_graphs(graphs[start : start + batch_size]).to(device)
        dt = (
            torch.tensor(desc_scaled[start : start + batch_size], dtype=torch.float32, device=device)
            if desc_scaled is not None and model.desc_dim > 0
            else None
        )
        out = model(bg, dt).squeeze(-1).detach().cpu().numpy()
        preds.append(target_scaler.inverse_transform(out))
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=np.float64)


def run_gnn_debug_checks(device: torch.device) -> dict[str, Any]:
    """Verify finite gradients, tiny-batch overfitting, single-vs-batch consistency, and permutation invariance."""
    torch.manual_seed(42)
    smiles = ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1", "CC(=O)O", "c1ccncc1"]
    graphs = [smiles_to_graph(s) for s in smiles]
    desc = _compute_desc_matrix(smiles)
    desc_s = StandardScaler().fit_transform(desc).astype(np.float32)
    y = np.array([-0.5, -1.0, -2.0, -1.2, -0.2, -0.8], dtype=np.float32)

    model = Phase2GNN(hidden_dim=32, message_steps=2, dropout=0.0, pooling="mean_sum", desc_dim=desc_s.shape[1]).to(device)
    model.eval()

    # 1. Single vs batch consistency
    single_preds = []
    for i in range(len(graphs)):
        bg_1 = collate_mol_graphs([graphs[i]]).to(device)
        dt_1 = torch.tensor(desc_s[i : i + 1], dtype=torch.float32, device=device)
        single_preds.append(float(model(bg_1, dt_1).item()))
    bg_all = collate_mol_graphs(graphs, y.tolist()).to(device)
    dt_all = torch.tensor(desc_s, dtype=torch.float32, device=device)
    batch_preds = model(bg_all, dt_all).squeeze(-1).detach().cpu().numpy()
    single_batch_max_diff = float(np.max(np.abs(np.array(single_preds) - batch_preds)))

    # 2. Permutation invariance on first graph
    g = graphs[0]
    perm = torch.tensor([2, 0, 1], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    g_perm = MolGraph(x=g.x[perm], edge_index=inv_perm[g.edge_index], edge_attr=g.edge_attr, num_nodes=g.num_nodes)
    p1 = model(collate_mol_graphs([g]).to(device), torch.tensor(desc_s[0:1], device=device))
    p2 = model(collate_mol_graphs([g_perm]).to(device), torch.tensor(desc_s[0:1], device=device))
    perm_diff = float(torch.max(torch.abs(p1 - p2)).item())

    # 3. Tiny-batch overfit & finite gradients
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    loss_fn = nn.MSELoss()
    losses = []
    all_finite = True
    for _ in range(35):
        opt.zero_grad()
        out = model(bg_all, dt_all)
        loss = loss_fn(out, bg_all.targets)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                all_finite = False
        opt.step()
        losses.append(float(loss.item()))

    return {
        "single_vs_batch_max_diff": single_batch_max_diff,
        "permutation_max_diff": perm_diff,
        "all_gradients_finite": all_finite,
        "tiny_overfit_initial_loss": losses[0],
        "tiny_overfit_final_loss": losses[-1],
        "passed": single_batch_max_diff < 1e-4 and perm_diff < 1e-4 and all_finite and losses[-1] < losses[0] * 0.25,
    }


def _train_single_phase2_gnn(
    tr_graphs: list[MolGraph],
    tr_desc_s: np.ndarray,
    tr_y: np.ndarray,
    va_graphs: list[MolGraph],
    va_desc_s: np.ndarray | None,
    va_y: np.ndarray | None,
    trial_cfg: dict[str, Any],
    max_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    target_scaler = TargetScaler.fit(tr_y)
    tr_y_s = target_scaler.transform(tr_y)
    use_desc = bool(trial_cfg.get("use_descriptors", True))
    desc_dim = tr_desc_s.shape[1] if use_desc else 0

    model = Phase2GNN(
        hidden_dim=int(trial_cfg["hidden_dim"]),
        message_steps=int(trial_cfg["message_steps"]),
        dropout=float(trial_cfg["dropout"]),
        pooling=str(trial_cfg.get("pooling", "mean_sum")),
        desc_dim=desc_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(trial_cfg["learning_rate"]), weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))
    loss_name = str(trial_cfg.get("loss", "huber")).lower()
    criterion = nn.L1Loss() if loss_name == "mae" else (nn.HuberLoss(delta=1.0) if loss_name == "huber" else nn.MSELoss())

    best_val_mae = float("inf")
    best_state: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(len(tr_graphs))
        tr_loss_sum = 0.0
        for start in range(0, len(perm), batch_size):
            sel = perm[start : start + batch_size]
            bg = collate_mol_graphs([tr_graphs[int(i)] for i in sel], [float(tr_y_s[int(i)]) for i in sel]).to(device)
            dt = torch.tensor(tr_desc_s[sel], dtype=torch.float32, device=device) if use_desc else None
            optimizer.zero_grad(set_to_none=True)
            pred = model(bg, dt)
            assert bg.targets is not None
            loss = criterion(pred, bg.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * bg.num_graphs
        scheduler.step()

        if va_graphs and va_y is not None and va_desc_s is not None:
            vp = predict_phase2_gnn(model, target_scaler, va_graphs, va_desc_s, device, batch_size=batch_size)
            val_mae = float(mean_absolute_error(va_y, vp))
        else:
            tp = predict_phase2_gnn(model, target_scaler, tr_graphs, tr_desc_s, device, batch_size=batch_size)
            val_mae = float(mean_absolute_error(tr_y, tp))

        history.append({"epoch": epoch, "train_loss": tr_loss_sum / max(1, len(tr_graphs)), "val_mae": val_mae})
        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if ckpt_path is not None:
        atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "target_scaler": target_scaler.state_dict(),
                "arch": {
                    "atom_dim": ATOM_FEAT_DIM,
                    "edge_dim": BOND_FEAT_DIM,
                    "hidden_dim": model.hidden_dim,
                    "message_steps": model.message_steps,
                    "dropout": model.dropout,
                    "pooling": model.pooling,
                    "desc_dim": model.desc_dim,
                },
                "best_val_mae": best_val_mae,
                "history": history,
            },
            ckpt_path,
        )

    return {"model": model, "target_scaler": target_scaler, "best_val_mae": best_val_mae, "history": history}


def tune_and_evaluate_task_phase2(
    task: str,
    df: pd.DataFrame,
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Tune classical baselines & Phase2GNN on train/val_select, pick validation champion, eval once on test."""
    seed = int(cfg["seed"])
    p2_pred_cfg = cfg["phase2"]["predictor"]
    feat_cfg = cfg["features"]
    radius = int(feat_cfg["morgan_radius"])
    nbits = int(feat_cfg["morgan_nbits"])

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_select_df = df[(df["split"] == "val") & (df["val_role"] == "val_select")].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    tr_smiles = train_df["canonical_smiles"].astype(str).tolist()
    te_smiles = test_df["canonical_smiles"].astype(str).tolist()
    y_tr = train_df["target"].to_numpy(dtype=np.float64)
    y_te = test_df["target"].to_numpy(dtype=np.float64)

    fp_tr, desc_tr, _ = featurize_smiles_list(tr_smiles, morgan_radius=radius, morgan_nbits=nbits)
    fp_te, desc_te, _ = featurize_smiles_list(te_smiles, morgan_radius=radius, morgan_nbits=nbits)

    desc_scaler = StandardScaler()
    desc_tr_s = desc_scaler.fit_transform(desc_tr).astype(np.float32)
    desc_te_s = desc_scaler.transform(desc_te).astype(np.float32)
    X_tr = np.hstack([fp_tr, desc_tr_s]).astype(np.float32)
    X_te = np.hstack([fp_te, desc_te_s]).astype(np.float32)

    use_val_select = len(val_select_df) >= 5
    if use_val_select:
        vs_smiles = val_select_df["canonical_smiles"].astype(str).tolist()
        y_vs = val_select_df["target"].to_numpy(dtype=np.float64)
        fp_vs, desc_vs, _ = featurize_smiles_list(vs_smiles, morgan_radius=radius, morgan_nbits=nbits)
        desc_vs_s = desc_scaler.transform(desc_vs).astype(np.float32)
        X_vs = np.hstack([fp_vs, desc_vs_s]).astype(np.float32)
        vs_graphs = [smiles_to_graph(s) for s in vs_smiles]
    else:
        y_vs, desc_vs_s, X_vs, vs_graphs = None, None, None, []

    tr_graphs = [smiles_to_graph(s) for s in tr_smiles]
    te_graphs = [smiles_to_graph(s) for s in te_smiles]

    # 1. Classical baselines
    mean_mdl = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    median_mdl = DummyRegressor(strategy="median").fit(X_tr, y_tr)

    # Ridge tuning
    best_alpha, best_ridge_val = float(cfg["baseline"]["ridge_alphas"][0]), float("inf")
    for alpha in cfg["baseline"]["ridge_alphas"]:
        af = float(alpha)
        if use_val_select and X_vs is not None and y_vs is not None:
            m = Ridge(alpha=af, random_state=seed).fit(X_tr, y_tr)
            mae = float(mean_absolute_error(y_vs, m.predict(X_vs)))
        else:
            kf = KFold(n_splits=min(3, len(X_tr)), shuffle=True, random_state=seed)
            mae = float(np.mean([mean_absolute_error(y_tr[va], Ridge(alpha=af, random_state=seed).fit(X_tr[tr], y_tr[tr]).predict(X_tr[va])) for tr, va in kf.split(X_tr)]))
        if mae < best_ridge_val:
            best_ridge_val = mae
            best_alpha = af
    ridge_mdl = Ridge(alpha=best_alpha, random_state=seed).fit(X_tr, y_tr)

    # RF tuning
    best_rf_p = {"n_estimators": int(cfg["baseline"]["rf_n_estimators"][0]), "max_depth": cfg["baseline"]["rf_max_depths"][0]}
    best_rf_val = float("inf")
    for ne in cfg["baseline"]["rf_n_estimators"]:
        for md in cfg["baseline"]["rf_max_depths"]:
            if use_val_select and X_vs is not None and y_vs is not None:
                m = RandomForestRegressor(n_estimators=int(ne), max_depth=md, random_state=seed, n_jobs=1).fit(X_tr, y_tr)
                mae = float(mean_absolute_error(y_vs, m.predict(X_vs)))
            else:
                kf = KFold(n_splits=min(3, len(X_tr)), shuffle=True, random_state=seed)
                mae = float(np.mean([mean_absolute_error(y_tr[va], RandomForestRegressor(n_estimators=int(ne), max_depth=md, random_state=seed, n_jobs=1).fit(X_tr[tr], y_tr[tr]).predict(X_tr[va])) for tr, va in kf.split(X_tr)]))
            if mae < best_rf_val:
                best_rf_val = mae
                best_rf_p = {"n_estimators": int(ne), "max_depth": md}
    rf_mdl = RandomForestRegressor(n_estimators=best_rf_p["n_estimators"], max_depth=best_rf_p["max_depth"], random_state=seed, n_jobs=1).fit(X_tr, y_tr)

    # 2. Sequential bounded Phase2GNN trials
    trials = list(p2_pred_cfg["tuning_trials"])
    max_ep = int(p2_pred_cfg["max_epochs"])
    pat = int(p2_pred_cfg["patience"])
    bsz = int(cfg["gnn"]["batch_size"])

    trial_results = []
    best_trial_cfg = trials[0]
    best_gnn_val = float("inf")

    for t_idx, t_cfg in enumerate(trials):
        t0 = time.perf_counter()
        if use_val_select:
            res = _train_single_phase2_gnn(
                tr_graphs, desc_tr_s, y_tr, vs_graphs, desc_vs_s, y_vs,
                t_cfg, max_ep, pat, bsz, seed + t_idx, device, ckpt_path=None,
            )
            val_mae = res["best_val_mae"]
        else:
            kf = KFold(n_splits=min(3, len(tr_graphs)), shuffle=True, random_state=seed)
            fold_maes = []
            for f_i, (tr_i, va_i) in enumerate(kf.split(tr_graphs)):
                res = _train_single_phase2_gnn(
                    [tr_graphs[i] for i in tr_i], desc_tr_s[tr_i], y_tr[tr_i],
                    [tr_graphs[i] for i in va_i], desc_tr_s[va_i], y_tr[va_i],
                    t_cfg, max_ep, pat, bsz, seed + t_idx * 10 + f_i, device, ckpt_path=None,
                )
                fold_maes.append(res["best_val_mae"])
            val_mae = float(np.mean(fold_maes))

        trial_results.append({"trial_index": t_idx, "config": t_cfg, "val_mae": val_mae, "wall_sec": round(time.perf_counter() - t0, 2)})
        if val_mae < best_gnn_val:
            best_gnn_val = val_mae
            best_trial_cfg = t_cfg

    # Train ensemble of best Phase2GNN trial
    ens_size = int(p2_pred_cfg["ensemble_size"])
    ckpt_dir = out_dir / "checkpoints" / task / "phase2_gnn"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gnn_members = []
    gnn_te_preds = []
    gnn_vs_preds = []
    for m_i in range(ens_size):
        m_seed = seed + m_i * 100
        ckpt_p = ckpt_dir / f"member_{m_seed}.pt"
        res = _train_single_phase2_gnn(
            tr_graphs, desc_tr_s, y_tr, vs_graphs, desc_vs_s, y_vs,
            best_trial_cfg, max_ep, pat, bsz, m_seed, device, ckpt_path=ckpt_p,
        )
        gnn_members.append(str(ckpt_p))
        gnn_te_preds.append(predict_phase2_gnn(res["model"], res["target_scaler"], te_graphs, desc_te_s, device, batch_size=bsz))
        if use_val_select and desc_vs_s is not None:
            gnn_vs_preds.append(predict_phase2_gnn(res["model"], res["target_scaler"], vs_graphs, desc_vs_s, device, batch_size=bsz))

    gnn_te_mean = np.mean(np.stack(gnn_te_preds, axis=0), axis=0)
    gnn_te_std = np.std(np.stack(gnn_te_preds, axis=0), axis=0, ddof=0) if ens_size > 1 else np.zeros_like(gnn_te_mean)
    if use_val_select and y_vs is not None and gnn_vs_preds:
        gnn_ens_val_mae = float(mean_absolute_error(y_vs, np.mean(np.stack(gnn_vs_preds, axis=0), axis=0)))
    else:
        gnn_ens_val_mae = best_gnn_val

    # Save classical bundle
    class_dir = out_dir / "checkpoints" / task / "phase2_classical"
    class_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"models": {"train_mean": mean_mdl, "train_median": median_mdl, "ridge": ridge_mdl, "random_forest": rf_mdl}, "desc_scaler": desc_scaler},
        class_dir / "classical_bundle.joblib",
    )

    val_scores = {"ridge": best_ridge_val, "random_forest": best_rf_val, "phase2_gnn_ensemble": gnn_ens_val_mae}
    champion_name = min(val_scores, key=lambda k: val_scores[k])

    test_preds = {
        "train_mean": mean_mdl.predict(X_te),
        "train_median": median_mdl.predict(X_te),
        "ridge": ridge_mdl.predict(X_te),
        "random_forest": rf_mdl.predict(X_te),
        "phase2_gnn_ensemble": gnn_te_mean,
    }
    test_metrics = {
        name: compute_extended_metrics(y_te, pred, seed=seed)
        for name, pred in test_preds.items()
    }

    # Error stratification for champion
    champ_pred = test_preds[champion_name]
    sims = compute_domain_similarities(te_smiles, tr_smiles, radius=radius, nbits=nbits)
    tr_scafs = set(train_df["scaffold_id"].astype(str))
    te_scafs = test_df["scaffold_id"].astype(str).tolist()
    seen_mask = np.array([sc in tr_scafs for sc in te_scafs], dtype=bool)
    mw_arr = desc_te[:, 0]

    strat = {
        "by_domain_similarity_0.30": {
            "in_domain": compute_extended_metrics(y_te[sims >= 0.30], champ_pred[sims >= 0.30], seed=seed),
            "out_of_domain": compute_extended_metrics(y_te[sims < 0.30], champ_pred[sims < 0.30], seed=seed),
        },
        "by_scaffold_novelty": {
            "seen_scaffold": compute_extended_metrics(y_te[seen_mask], champ_pred[seen_mask], seed=seed),
            "unseen_scaffold": compute_extended_metrics(y_te[~seen_mask], champ_pred[~seen_mask], seed=seed),
        },
        "by_mw_bin": {
            "mw_le_200": compute_extended_metrics(y_te[mw_arr <= 200], champ_pred[mw_arr <= 200], seed=seed),
            "mw_200_350": compute_extended_metrics(y_te[(mw_arr > 200) & (mw_arr <= 350)], champ_pred[(mw_arr > 200) & (mw_arr <= 350)], seed=seed),
            "mw_gt_350": compute_extended_metrics(y_te[mw_arr > 350], champ_pred[mw_arr > 350], seed=seed),
        },
    }

    pred_df = test_df[["molecule_id", "canonical_smiles", "scaffold_id", "target", "unit"]].copy()
    for name, arr in test_preds.items():
        pred_df[f"pred_{name}"] = arr
    pred_df["pred_phase2_gnn_std"] = gnn_te_std
    pred_df["pred_champion"] = champ_pred
    pred_df["champion_name"] = champion_name
    pred_df["max_train_tanimoto"] = sims
    pred_df["mol_weight"] = mw_arr

    pred_path = out_dir / "predictors" / f"{task}_test_predictions.csv"
    atomic_write_text(pred_path, pred_df.to_csv(index=False))

    summary = {
        "task": task,
        "unit": str(df["unit"].iloc[0]) if "unit" in df.columns and not df.empty else "",
        "selection_source": "val_select" if use_val_select else "train_3fold_cv",
        "validation_mae_scores": val_scores,
        "champion_model": champion_name,
        "best_gnn_trial_config": best_trial_cfg,
        "gnn_tuning_trials": trial_results,
        "gnn_member_checkpoints": gnn_members,
        "classical_hyperparams": {"ridge_alpha": best_alpha, "random_forest": best_rf_p},
        "test_metrics": test_metrics,
        "champion_error_stratification": strat,
        "predictions_path": str(pred_path),
    }
    atomic_write_json(out_dir / "predictors" / f"{task}_predictor_summary.json", summary)
    return summary
