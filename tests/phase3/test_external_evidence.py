"""Phase 3 tests for mocked PubChem lookup, offline cache, and external reference guards."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from molgenesis.phase3.external_evidence import PubChemLookupClient
from molgenesis.phase3.validation import validate_against_external_references


def test_pubchem_lookup_mocked_and_offline_cache(tmp_path: Path) -> None:
    cache_p = tmp_path / "cache.jsonl"
    client = PubChemLookupClient(cache_path=cache_p, min_interval_seconds=0.0, offline=False)

    mock_post = MagicMock(status_code=404)
    with patch("requests.post", return_value=mock_post):
        r404 = client.lookup_smiles("Oc1ccccc1")
        assert r404["pubchem_identity_status"] == "NOT_FOUND_AT_LOOKUP"

    # Reload offline -> served from cache
    client_off = PubChemLookupClient(cache_path=cache_p, offline=True)
    cached = client_off.lookup_smiles("Oc1ccccc1")
    assert cached["from_cache"] is True
    assert cached["pubchem_identity_status"] == "NOT_FOUND_AT_LOOKUP"


def test_external_validation_excludes_training_overlap(tmp_path: Path) -> None:
    sl = pd.DataFrame(
        {
            "candidate_id": ["c1", "c2"],
            "canonical_smiles": ["CCO", "Oc1ccccc1"],
            "pred_logS": [-0.3, -1.2],
            "training_overlap": [True, False],
            "evidence_class": ["E2_REFERENCE_IDENTITY", "E1_MODEL_AGREEMENT"],
        }
    )
    ref_csv = tmp_path / "ext.csv"
    pd.DataFrame(
        {
            "smiles": ["CCO", "Oc1ccccc1"],
            "measured_logS": [-0.35, -1.1],
            "unit": ["log10(mol/L)", "log10(mol/L)"],
            "temperature_c": [25.0, 25.0],
            "ph": [7.0, 7.0],
            "reference_id": ["R1", "R2"],
        }
    ).to_csv(ref_csv, index=False)

    res = validate_against_external_references(sl, None, ref_csv, train_smiles={"CCO"}, output_dir=tmp_path / "ext_out")
    # Only Oc1ccccc1 counts as independent (CCO is training_overlap)
    assert res["valid_independent_labels"] == 1
