"""Chemistry utilities: safe SMILES parsing, domain filtering, descriptors, fingerprints, scaffolds.

Note: Domain and structural filters implemented here are conservative educational checks
for ordinary small organic molecules. Passing these filters does NOT prove chemical safety,
non-toxicity, synthesizability, or novelty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

# Suppress noisy RDKit stderr warnings during bulk invalid-SMILES parsing
RDLogger.DisableLog("rdApp.*")

# Conservative SMARTS patterns for reactive / excluded hazard classes in educational screening
EXCLUDED_SMARTS: dict[str, str] = {
    "azide": "[N-]=[N+]=[N-]",
    "peroxide": "[OX2][OX2]",
    "nitroso": "[NX2]=[OX1]",
    "acyl_halide": "[CX3](=[OX1])[F,Cl,Br,I]",
    "isocyanate": "[NX2]=[CX2]=[OX1]",
    "diazo": "[CX3]=[N+]=[N-]",
}

_COMPILED_EXCLUDED_SMARTS: dict[str, Chem.Mol] = {
    name: Chem.MolFromSmarts(pat)
    for name, pat in EXCLUDED_SMARTS.items()
    if Chem.MolFromSmarts(pat) is not None
}

DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mol_weight",
    "clogp",
    "hbd",
    "hba",
    "tpsa",
    "rotatable_bonds",
    "ring_count",
    "aromatic_rings",
    "heavy_atoms",
    "fraction_csp3",
)


@dataclass(frozen=True)
class DomainCheckResult:
    """Outcome of parsing and checking a SMILES string against the chemical domain."""

    valid: bool
    accepted: bool
    canonical_smiles: str | None
    scaffold_id: str | None
    reason: str | None
    domain_version: str


def check_molecule(smiles: Any, chemistry_cfg: dict[str, Any]) -> DomainCheckResult:
    """Parse SMILES, canonicalize, and check against the configured organic domain."""
    domain_version = str(chemistry_cfg.get("domain_version", "1.0.0"))
    if not isinstance(smiles, str) or not smiles.strip():
        return DomainCheckResult(False, False, None, None, "empty_or_non_string_smiles", domain_version)

    raw_smiles = smiles.strip()
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return DomainCheckResult(False, False, None, None, "rdkit_parse_failed", domain_version)

    allow_disconnected = bool(chemistry_cfg.get("allow_disconnected", False))
    if not allow_disconnected and len(Chem.GetMolFrags(mol)) > 1:
        return DomainCheckResult(True, False, None, None, "disconnected_or_salt", domain_version)

    allowed_elements = set(chemistry_cfg.get("allowed_elements", []))
    allow_radicals = bool(chemistry_cfg.get("allow_radicals", False))
    allow_isotopes = bool(chemistry_cfg.get("allow_isotopes", False))

    for atom in mol.GetAtoms():
        if allowed_elements and atom.GetSymbol() not in allowed_elements:
            return DomainCheckResult(
                True, False, None, None, f"unsupported_element:{atom.GetSymbol()}", domain_version
            )
        if not allow_radicals and atom.GetNumRadicalElectrons() > 0:
            return DomainCheckResult(True, False, None, None, "radical_not_allowed", domain_version)
        if not allow_isotopes and atom.GetIsotope() != 0:
            return DomainCheckResult(True, False, None, None, "isotope_not_allowed", domain_version)

    heavy_atoms = mol.GetNumHeavyAtoms()
    min_heavy = int(chemistry_cfg.get("min_heavy_atoms", 3))
    max_heavy = int(chemistry_cfg.get("max_heavy_atoms", 50))
    if heavy_atoms < min_heavy or heavy_atoms > max_heavy:
        return DomainCheckResult(
            True, False, None, None, f"heavy_atoms_out_of_range:{heavy_atoms}", domain_version
        )

    mw = float(Descriptors.MolWt(mol))
    max_mw = float(chemistry_cfg.get("max_molecular_weight", 700.0))
    if not np.isfinite(mw) or mw > max_mw:
        return DomainCheckResult(True, False, None, None, f"mw_exceeds_limit:{mw:.2f}", domain_version)

    for hazard_name, pat in _COMPILED_EXCLUDED_SMARTS.items():
        if mol.HasSubstructMatch(pat):
            return DomainCheckResult(
                True, False, None, None, f"excluded_functional_group:{hazard_name}", domain_version
            )

    preserve_stereo = bool(chemistry_cfg.get("preserve_stereochemistry", True))
    canonical = Chem.MolToSmiles(mol, isomericSmiles=preserve_stereo, canonical=True)
    if not canonical:
        return DomainCheckResult(True, False, None, None, "canonicalization_failed", domain_version)

    scaffold_id = compute_scaffold_id(mol, canonical)
    return DomainCheckResult(True, True, canonical, scaffold_id, None, domain_version)


def compute_scaffold_id(mol: Chem.Mol, canonical_smiles: str) -> str:
    """Compute Murcko scaffold SMILES, with explicit handling for acyclic molecules."""
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if scaffold and scaffold.strip():
        return scaffold
    return f"ACYCLIC::{canonical_smiles}"


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Compute compact physicochemical descriptors for a validated RDKit Mol."""
    vals = {
        "mol_weight": float(Descriptors.MolWt(mol)),
        "clogp": float(Descriptors.MolLogP(mol)),
        "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "ring_count": float(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
    }
    for k, v in vals.items():
        if not np.isfinite(v):
            raise ValueError(f"Non-finite descriptor {k}={v}")
    return vals


def compute_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = 2,
    nbits: int = 1024,
) -> np.ndarray:
    """Compute binary Morgan fingerprint as a float32 numpy array of shape (nbits,)."""
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
        fp = gen.GetFingerprint(mol)
    except Exception:
        from rdkit.Chem import AllChem

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)

    arr = np.zeros((nbits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def max_tanimoto_similarity(query_fp: np.ndarray, reference_fps: np.ndarray) -> float:
    """Compute maximum Tanimoto similarity between a binary query vector and reference matrix."""
    if reference_fps.shape[0] == 0:
        return 0.0
    q = query_fp > 0
    refs = reference_fps > 0
    intersection = np.logical_and(refs, q).sum(axis=1).astype(np.float64)
    union = np.logical_or(refs, q).sum(axis=1).astype(np.float64)
    sims = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    return float(np.max(sims))
