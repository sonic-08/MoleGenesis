"""Phase 3 tests for supported-only shortlist filtering, training-overlap exclusion, and determinism."""

from pathlib import Path

import pandas as pd

from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.ranking import build_phase3_shortlists


def test_shortlist_excludes_unsupported_and_training_overlap(tmp_path: Path) -> None:
    pol_cfg = load_yaml_dict("configs/phase3/candidate_policy_v3.yaml")
    obj_cfg = load_yaml_dict("configs/phase3/objectives_v3.yaml")
    id_pol = ChemistryIdentityPolicy.from_policy_config(pol_cfg)

    cand_df = pd.DataFrame(
        {
            "canonical_smiles": ["CCO", "c1ccccc1", "Oc1ccccc1", "c1ccncc1"],
            "domain_status": ["supported", "unsupported", "supported", "borderline"],
            "domain_similarity": [0.9, 0.1, 0.5, 0.25],
            "pred_logS": [-0.3, 1.5, -1.2, -0.5],
            "mol_weight": [150.0, 200.0, 200.0, 180.0],
            "source_dataset_overlap": ["esol_train", "none", "none", "none"],
            "cross_model_std": [0.1, 0.2, 0.2, 0.3],
        }
    )
    res = build_phase3_shortlists(
        cand_df=cand_df,
        pol_cfg=pol_cfg,
        obj_cfg=obj_cfg,
        identity_policy=id_pol,
        train_smiles={"CCO"},
        output_dir=tmp_path / "sl",
        run_id="test_sl",
    )
    assert res["eligible_supported"] == 1  # only Oc1ccccc1
    sl = pd.read_csv(tmp_path / "sl" / "phase3_shortlist.csv")
    assert sl["canonical_smiles"].tolist() == ["Oc1ccccc1"]
    assert pd.isna(sl["measured_logS"]).all()
