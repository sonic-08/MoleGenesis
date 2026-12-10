"""Baseline property prediction models (Train-Mean, Ridge, Random Forest) and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from molgenesis.features import featurize_smiles_list


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R2, sample count, and bootstrap 95% CIs."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    n = int(len(y_t))
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "r2": None}

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p)) if n >= 2 and np.std(y_t) > 1e-12 else None

    result: dict[str, Any] = {"n": n, "mae": mae, "rmse": rmse, "r2": r2}
    if n >= 10 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        maes = []
        rmses = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            maes.append(mean_absolute_error(y_t[idx], y_p[idx]))
            rmses.append(np.sqrt(mean_squared_error(y_t[idx], y_p[idx])))
        result["mae_ci95"] = [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))]
        result["rmse_ci95"] = [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))]
    return result


def _combine_features(fps: np.ndarray, descs_scaled: np.ndarray) -> np.ndarray:
    return np.hstack([fps, descs_scaled]).astype(np.float32)


def train_and_evaluate_baselines(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Train Train-Mean, Ridge, and RandomForest on train split, tune on val_select/CV, eval on test."""
    seed = int(cfg["seed"])
    feat_cfg = cfg["features"]
    base_cfg = cfg["baseline"]
    radius = int(feat_cfg["morgan_radius"])
    nbits = int(feat_cfg["morgan_nbits"])

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_select_df = df[(df["split"] == "val") & (df["val_role"] == "val_select")].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError("Train and test splits must be non-empty for baseline training.")

    fp_tr, desc_tr, schema = featurize_smiles_list(
        train_df["canonical_smiles"].tolist(), morgan_radius=radius, morgan_nbits=nbits
    )
    scaler = StandardScaler()
    desc_tr_s = scaler.fit_transform(desc_tr)
    X_train = _combine_features(fp_tr, desc_tr_s)
    y_train = train_df["target"].to_numpy(dtype=np.float64)

    use_val_select = len(val_select_df) >= 5
    if use_val_select:
        fp_vs, desc_vs, _ = featurize_smiles_list(
            val_select_df["canonical_smiles"].tolist(), morgan_radius=radius, morgan_nbits=nbits
        )
        X_vs = _combine_features(fp_vs, scaler.transform(desc_vs))
        y_vs = val_select_df["target"].to_numpy(dtype=np.float64)
    else:
        X_vs, y_vs = None, None

    fp_te, desc_te, _ = featurize_smiles_list(
        test_df["canonical_smiles"].tolist(), morgan_radius=radius, morgan_nbits=nbits
    )
    X_test = _combine_features(fp_te, scaler.transform(desc_te))
    y_test = test_df["target"].to_numpy(dtype=np.float64)

    # 1. Train-mean baseline
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)

    # 2. Ridge regression tuned on val_select or train-only 3-fold CV
    best_alpha = float(base_cfg["ridge_alphas"][0])
    best_ridge_rmse = float("inf")
    for alpha in base_cfg["ridge_alphas"]:
        alpha_f = float(alpha)
        if use_val_select and X_vs is not None and y_vs is not None:
            m = Ridge(alpha=alpha_f, random_state=seed)
            m.fit(X_train, y_train)
            rmse = float(np.sqrt(mean_squared_error(y_vs, m.predict(X_vs))))
        else:
            kf = KFold(n_splits=min(3, len(X_train)), shuffle=True, random_state=seed)
            rmses = []
            for tr_i, va_i in kf.split(X_train):
                m = Ridge(alpha=alpha_f, random_state=seed)
                m.fit(X_train[tr_i], y_train[tr_i])
                rmses.append(np.sqrt(mean_squared_error(y_train[va_i], m.predict(X_train[va_i]))))
            rmse = float(np.mean(rmses))
        if rmse < best_ridge_rmse:
            best_ridge_rmse = rmse
            best_alpha = alpha_f

    ridge_model = Ridge(alpha=best_alpha, random_state=seed)
    ridge_model.fit(X_train, y_train)

    # 3. RandomForest tuned on val_select or train-only 3-fold CV
    best_rf_params: dict[str, Any] = {
        "n_estimators": int(base_cfg["rf_n_estimators"][0]),
        "max_depth": base_cfg["rf_max_depths"][0],
    }
    best_rf_rmse = float("inf")
    for n_est in base_cfg["rf_n_estimators"]:
        for depth in base_cfg["rf_max_depths"]:
            if use_val_select and X_vs is not None and y_vs is not None:
                m = RandomForestRegressor(
                    n_estimators=int(n_est), max_depth=depth, random_state=seed, n_jobs=1
                )
                m.fit(X_train, y_train)
                rmse = float(np.sqrt(mean_squared_error(y_vs, m.predict(X_vs))))
            else:
                kf = KFold(n_splits=min(3, len(X_train)), shuffle=True, random_state=seed)
                rmses = []
                for tr_i, va_i in kf.split(X_train):
                    m = RandomForestRegressor(
                        n_estimators=int(n_est), max_depth=depth, random_state=seed, n_jobs=1
                    )
                    m.fit(X_train[tr_i], y_train[tr_i])
                    rmses.append(np.sqrt(mean_squared_error(y_train[va_i], m.predict(X_train[va_i]))))
                rmse = float(np.mean(rmses))
            if rmse < best_rf_rmse:
                best_rf_rmse = rmse
                best_rf_params = {"n_estimators": int(n_est), "max_depth": depth}

    rf_model = RandomForestRegressor(
        n_estimators=best_rf_params["n_estimators"],
        max_depth=best_rf_params["max_depth"],
        random_state=seed,
        n_jobs=1,
    )
    rf_model.fit(X_train, y_train)

    models = {
        "train_mean": dummy,
        "ridge": ridge_model,
        "random_forest": rf_model,
    }

    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    bundle_path = ckpt_path / "baseline_bundle.joblib"
    joblib.dump(
        {
            "models": models,
            "scaler": scaler,
            "feature_schema": schema,
            "hyperparameters": {
                "ridge": {"alpha": best_alpha},
                "random_forest": best_rf_params,
            },
        },
        bundle_path,
    )

    test_preds: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {
        "selection_source": "val_select" if use_val_select else "train_cv",
        "hyperparameters": {
            "ridge": {"alpha": best_alpha, "selection_rmse": best_ridge_rmse},
            "random_forest": {**best_rf_params, "selection_rmse": best_rf_rmse},
        },
        "feature_schema": schema,
        "models": {},
    }

    for name, mdl in models.items():
        y_pred_tr = mdl.predict(X_train)
        y_pred_te = mdl.predict(X_test)
        test_preds[name] = y_pred_te
        metrics["models"][name] = {
            "train": compute_regression_metrics(y_train, y_pred_tr, seed=seed),
            "test": compute_regression_metrics(y_test, y_pred_te, seed=seed),
        }
        if use_val_select and X_vs is not None and y_vs is not None:
            metrics["models"][name]["val_select"] = compute_regression_metrics(
                y_vs, mdl.predict(X_vs), seed=seed
            )

    pred_df = test_df[["molecule_id", "canonical_smiles", "scaffold_id", "target", "unit"]].copy()
    for name, arr in test_preds.items():
        pred_df[f"pred_{name}"] = arr

    return {
        "metrics": metrics,
        "predictions_df": pred_df,
        "bundle_path": str(bundle_path),
    }
