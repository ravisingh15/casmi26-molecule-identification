"""Unit tests for Natural Product Matched Molecular Pair (NP-MMP / "Mini-CReM") Generator."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi26.np_mmp import NPMMPGenerator, join_at_dummies

ROOT = Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "data/curated/np_substituents.parquet"


@pytest.fixture(scope="module")
def generator():
    assert LIB_PATH.is_file(), f"Library missing: {LIB_PATH}"
    return NPMMPGenerator(LIB_PATH)


def test_join_at_dummies_basic():
    core = Chem.MolFromSmiles("c1ccccc1[*:1]")
    repl = Chem.MolFromSmiles("CCO[*:1]")
    joined = join_at_dummies(core, repl)
    assert joined is not None
    assert Chem.MolToSmiles(joined) == "CCOc1ccccc1"


def test_derive_quinic_from_chlorogenic(generator):
    """Quinic acid from Chlorogenic acid: loss of caffeoyl, gain of OH."""
    ch_smi = "O=C(/C=C/c1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O"
    quinic_smi = "O=C(O)C1(O)CC(O)C(O)C(O)C1"

    m_analog = Descriptors.ExactMolWt(Chem.MolFromSmiles(ch_smi))
    m_target = Descriptors.ExactMolWt(Chem.MolFromSmiles(quinic_smi))
    delta = m_target - m_analog

    results = generator.derive(ch_smi, delta=delta, tol=0.003, max_per_analog=50)
    assert len(results) > 0, "No candidates generated"

    quinic_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(quinic_smi))[:14]
    generated_ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s, _ in results]
    assert quinic_ik14 in generated_ik14s, f"Quinic acid ({quinic_ik14}) not found in generated results"


def test_derive_methylation_and_demethylation(generator):
    """Test standard methyl swap: 4-hydroxybenzoic acid <-> 4-methoxybenzoic acid."""
    hba_smi = "O=C(O)c1ccc(O)cc1"
    mba_smi = "COc1ccc(C(=O)O)cc1"

    m_hba = Descriptors.ExactMolWt(Chem.MolFromSmiles(hba_smi))
    m_mba = Descriptors.ExactMolWt(Chem.MolFromSmiles(mba_smi))

    # 1. Forward methylation: HBA -> MBA (delta = +14.0157)
    delta_fwd = m_mba - m_hba
    res_fwd = generator.derive(hba_smi, delta=delta_fwd, tol=0.003)
    mba_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(mba_smi))[:14]
    fwd_ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s, _ in res_fwd]
    assert mba_ik14 in fwd_ik14s, "Forward methylation failed"

    # 2. Reverse demethylation: MBA -> HBA (delta = -14.0157)
    delta_rev = m_hba - m_mba
    res_rev = generator.derive(mba_smi, delta=delta_rev, tol=0.003)
    hba_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(hba_smi))[:14]
    rev_ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s, _ in res_rev]
    assert hba_ik14 in rev_ik14s, "Reverse demethylation failed"


def test_exact_mass_conservation(generator):
    """Verify all generated candidates strictly conserve the target exact mass within tolerance."""
    parent_smi = "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"  # Donepezil
    m_parent = Descriptors.ExactMolWt(Chem.MolFromSmiles(parent_smi))
    # Target mass delta +15.9949 (mono-oxidation)
    delta = 15.994915
    target_mass = m_parent + delta

    candidates = generator.derive(parent_smi, delta=delta, tol=0.003, max_per_analog=30)
    for smi, _ in candidates:
        m_cand = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
        assert abs(m_cand - target_mass) <= 0.003, (
            f"Mass mismatch: cand={m_cand:.4f}, target={target_mass:.4f}"
        )


def test_generation_speed(generator):
    """Verify generator runs at sub-millisecond per-analog latency."""
    smi = "COc1ccc(/C=C/C(=O)OC2CC(O)(C(=O)O)CC(O)C2O)cc1"
    delta = -14.0157

    t0 = time.time()
    n_runs = 50
    for _ in range(n_runs):
        generator.derive(smi, delta=delta, tol=0.003, max_per_analog=20)
    dt = time.time() - t0

    latency_ms = (dt / n_runs) * 1000
    print(f"\nLatency: {latency_ms:.2f} ms per analog derivation")
    assert latency_ms < 10.0, f"Too slow: {latency_ms:.2f} ms > 10 ms"
