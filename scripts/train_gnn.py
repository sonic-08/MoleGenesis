"""Train and evaluate compact GNN ensemble for molecular property prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import (
    RunManifest,
    atomic_write_json,
    atomic_write_text,
    resolve_run_dir,
    sha256_file,
)
from molgenesis.baseline import compute_regression_metrics
from molgenesis.config import config_hash, load_config, save_resolved_config
from molgenesis.gnn import predict_gnn_ensemble, train_gnn_member
from molgenesis.graph import smiles_to_graph
from molgenesis.runtime import configure_logging, get_environment_snapshot, resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train compact GNN ensemble.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--task", type=str, default=None, help="Optional single task override.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if compatible.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "train_gnn.log")
    save_resolved_config(cfg, run_dir / "config.resolved.yaml")
    env = get_environment_snapshot(args.workdir)
    atomic_write_json(run_dir / "environment.json", env)

    cfg_h = config_hash(cfg)
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=cfg_h, seed=seed, device=str(device), git_revision=env["git"]["commit"]
    )

    tasks = [args.task] if args.task else list(cfg["data"]["tasks"])
    ensemble_size = int(cfg["gnn"]["ensemble_size"])
    manifest.start_stage("train_gnn", inputs={"tasks": tasks, "ensemble_size": ensemble_size})
    outputs: dict[str, Path] = {}
    model_ids: list[str] = []

    try:
        for task in tasks:
            split_path = Path(args.workdir) / "splits" / f"{task}.csv"
            if not split_path.exists():
                raise FileNotFoundError(f"Split file not found: {split_path}")
            split_h = sha256_file(split_path)
            df = pd.read_csv(split_path)

            train_df = df[df["split"] == "train"].reset_index(drop=True)
            val_select_df = df[(df["split"] == "val") & (df["val_role"] == "val_select")].reset_index(drop=True)
            test_df = df[df["split"] == "test"].reset_index(drop=True)

            tr_graphs = [smiles_to_graph(s) for s in train_df["canonical_smiles"]]
            tr_y = train_df["target"].to_numpy()
            vs_graphs = [smiles_to_graph(s) for s in val_select_df["canonical_smiles"]]
            vs_y = val_select_df["target"].to_numpy()
            te_graphs = [smiles_to_graph(s) for s in test_df["canonical_smiles"]]
            te_y = test_df["target"].to_numpy()

            member_ckpts: list[Path] = []
            member_summaries: list[dict] = []
            for m_idx in range(ensemble_size):
                m_seed = seed + m_idx * 100
                set_seed(m_seed)
                ckpt_dir = run_dir / "checkpoints" / task / "gnn" / str(m_seed)
                res = train_gnn_member(
                    train_graphs=tr_graphs,
                    train_targets=tr_y,
                    val_graphs=vs_graphs,
                    val_targets=vs_y,
                    cfg=cfg,
                    member_seed=m_seed,
                    checkpoint_dir=ckpt_dir,
                    device=device,
                    cfg_hash=cfg_h,
                    split_hash=split_h,
                    resume=args.resume,
                )
                best_p = Path(res["best_path"])
                member_ckpts.append(best_p)
                outputs[f"{task}_gnn_member_{m_seed}"] = best_p
                model_ids.append(f"{task}_gnn_{m_seed}")
                member_summaries.append(
                    {"member_seed": m_seed, "best_val_rmse": res["best_val_rmse"], "checkpoint": str(best_p)}
                )

            te_mean, te_std = predict_gnn_ensemble(
                member_ckpts, te_graphs, device=device, batch_size=int(cfg["gnn"]["batch_size"])
            )
            tr_mean, _ = predict_gnn_ensemble(
                member_ckpts, tr_graphs, device=device, batch_size=int(cfg["gnn"]["batch_size"])
            )

            metrics = {
                "task": task,
                "ensemble_size": ensemble_size,
                "members": member_summaries,
                "train": compute_regression_metrics(tr_y, tr_mean, seed=seed),
                "test": compute_regression_metrics(te_y, te_mean, seed=seed),
            }
            if vs_graphs:
                vs_mean, _ = predict_gnn_ensemble(
                    member_ckpts, vs_graphs, device=device, batch_size=int(cfg["gnn"]["batch_size"])
                )
                metrics["val_select"] = compute_regression_metrics(vs_y, vs_mean, seed=seed)

            metrics_path = run_dir / "metrics" / task / "gnn" / f"{seed}.json"
            atomic_write_json(metrics_path, metrics)
            outputs[f"{task}_gnn_metrics"] = metrics_path

            pred_df = test_df[["molecule_id", "canonical_smiles", "scaffold_id", "target", "unit"]].copy()
            pred_df["pred_mean"] = te_mean
            pred_df["pred_std"] = te_std
            pred_path = run_dir / "predictions" / f"{task}_gnn_test.csv"
            atomic_write_text(pred_path, pred_df.to_csv(index=False))
            outputs[f"{task}_gnn_predictions"] = pred_path

            logger.info(
                "Task=%s | GNN ensemble(%d) test MAE=%.4f RMSE=%.4f R2=%s",
                task,
                ensemble_size,
                metrics["test"]["mae"],
                metrics["test"]["rmse"],
                f"{metrics['test']['r2']:.4f}" if metrics["test"]["r2"] is not None else "N/A",
            )

        manifest.complete_stage("train_gnn", outputs=outputs, model_ids=model_ids)
        return 0
    except Exception as exc:
        manifest.fail_stage("train_gnn", str(exc))
        logger.exception("GNN training failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
