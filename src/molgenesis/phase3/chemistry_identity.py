"""Phase 3-B: Versioned RDKit chemical identity normalization and duplicate auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from molgenesis.phase3.provenance import dict_hash

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()


@dataclass(frozen=True)
class IdentityRecord:
    valid: bool
    error: str | None
    original_smiles: str
    canonical_isomeric_smiles: str | None
    connectivity_smiles: str | None
    tautomer_canonical_smiles: str | None
    inchikey_if_available: str | None
    molecular_formula: str | None
    heavy_atoms: int | None
    formal_charge: int | None
    num_fragments: int | None
    scaffold_id: str | None
    mol_weight: float | None


class ChemistryIdentityPolicy:
    """Explicit, versioned molecular identity normalizer."""

    def __init__(
        self,
        standardization_version: str = "3.0.0",
        stereo_sensitive: bool = True,
        allow_disconnected: bool = False,
        tautomer_separate_view: bool = True,
    ) -> None:
        self.standardization_version = standardization_version
        self.stereo_sensitive = bool(stereo_sensitive)
        self.allow_disconnected = bool(allow_disconnected)
        self.tautomer_separate_view = bool(tautomer_separate_view)

    @classmethod
    def from_policy_config(cls, policy_cfg: dict[str, Any]) -> "ChemistryIdentityPolicy":
        ci = policy_cfg.get("chemical_identity", {})
        return cls(
            standardization_version=str(ci.get("standardization_version", "3.0.0")),
            stereo_sensitive=bool(ci.get("stereo_sensitive", True)),
            allow_disconnected=bool(ci.get("allow_disconnected", False)),
            tautomer_separate_view=bool(ci.get("tautomer_separate_view", True)),
        )

    def policy_hash(self) -> str:
        return dict_hash(
            {
                "version": self.standardization_version,
                "stereo_sensitive": self.stereo_sensitive,
                "allow_disconnected": self.allow_disconnected,
                "tautomer_separate_view": self.tautomer_separate_view,
            }
        )

    def normalize(self, smiles: Any) -> IdentityRecord:
        if not isinstance(smiles, str) or not smiles.strip():
            return IdentityRecord(False, "empty_or_non_string", str(smiles), None, None, None, None, None, None, None, None, None, None)

        raw = smiles.strip()
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return IdentityRecord(False, "rdkit_parse_failed", raw, None, None, None, None, None, None, None, None, None, None)

        frags = Chem.GetMolFrags(mol)
        if not self.allow_disconnected and len(frags) > 1:
            return IdentityRecord(False, "multi_fragment_or_salt_rejected", raw, None, None, None, None, None, None, None, len(frags), None, None)

        can_iso = Chem.MolToSmiles(mol, isomericSmiles=self.stereo_sensitive, canonical=True)
        conn_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)

        taut_smi = None
        if self.tautomer_separate_view:
            try:
                t_mol = _TAUTOMER_ENUM.Canonicalize(mol)
                taut_smi = Chem.MolToSmiles(t_mol, isomericSmiles=self.stereo_sensitive, canonical=True)
            except Exception:
                taut_smi = can_iso

        try:
            ik = Chem.MolToInchiKey(mol) or None
        except Exception:
            ik = None

        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        scaffold_id = scaf if scaf and scaf.strip() else f"ACYCLIC::{can_iso}"

        return IdentityRecord(
            valid=True,
            error=None,
            original_smiles=raw,
            canonical_isomeric_smiles=can_iso,
            connectivity_smiles=conn_smi,
            tautomer_canonical_smiles=taut_smi,
            inchikey_if_available=ik,
            molecular_formula=rdMolDescriptors.CalcMolFormula(mol),
            heavy_atoms=int(mol.GetNumHeavyAtoms()),
            formal_charge=int(Chem.GetFormalCharge(mol)),
            num_fragments=len(frags),
            scaffold_id=scaffold_id,
            mol_weight=float(Descriptors.MolWt(mol)),
        )


def audit_identity_duplicates(smiles_list: list[str], policy: ChemistryIdentityPolicy) -> dict[str, Any]:
    """Audit duplicates across isomeric, connectivity-only, and tautomer views."""
    records = [policy.normalize(s) for s in smiles_list]
    valid = [r for r in records if r.valid]
    iso_set = {r.canonical_isomeric_smiles for r in valid}
    conn_set = {r.connectivity_smiles for r in valid}
    taut_set = {r.tautomer_canonical_smiles for r in valid}
    return {
        "total_input": len(smiles_list),
        "valid_count": len(valid),
        "invalid_count": len(smiles_list) - len(valid),
        "unique_isomeric": len(iso_set),
        "unique_connectivity": len(conn_set),
        "unique_tautomer": len(taut_set),
        "records": [asdict(r) for r in records],
    }
