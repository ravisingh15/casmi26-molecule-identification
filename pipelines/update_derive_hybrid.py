"""Build and install hybrid derive.py (SMARTS + NP-MMP) into external model trees.

Embeds 3,252 curated Natural Product Matched Molecular Pair substituents (31 KB zlib blob)
directly into derive.py to power Class 3 de novo generation without external dependencies.
"""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBST_PARQUET = ROOT / "data/curated/np_substituents.parquet"

TARGET_PATHS = [
    ROOT / "external/v4b_models/code/casmi/derive.py",
    ROOT / "external/v4b_code/derive.py",
    ROOT / "external/v4b_pkg/casmi/derive.py",
]


def generate_derive_code() -> str:
    if not SUBST_PARQUET.is_file():
        raise FileNotFoundError(f"Substituent bank missing: {SUBST_PARQUET}")

    df = pd.read_parquet(SUBST_PARQUET)
    subst_data = [
        (float(row.exact_mass), row.subst_smiles, int(row.occurrence_count))
        for row in df.itertuples()
    ]
    json_bytes = json.dumps(subst_data, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(json_bytes, level=9)
    b64_blob = base64.b64encode(compressed).decode("ascii")

    # Read base SMARTS from current derive.py up to `def combo_masses(`
    base_derive = TARGET_PATHS[0].read_text(encoding="utf-8")
    split_marker = "def combo_masses("
    idx = base_derive.find(split_marker)
    if idx == -1:
        raise ValueError(f"Marker '{split_marker}' not found in derive.py")

    header_and_smarts = base_derive[:idx]

    # Hybrid NP-MMP extension code
    hybrid_code = f'''# --- Data-Driven Natural Product Matched Molecular Pair (NP-MMP) Extension ---
_NP_SUBST_BLOB = "{b64_blob}"
_MMP_INIT = False
_MMP_MASSES: np.ndarray = np.array([], dtype=np.float64)
_MMP_SMILES: list = []
_MMP_COUNTS: list = []
_MMP_MOLS: dict = {{}}
_MMP_PAIRWISE_DELTAS: np.ndarray = np.array([], dtype=np.float64)


def _init_mmp():
    global _MMP_INIT, _MMP_MASSES, _MMP_SMILES, _MMP_COUNTS, _MMP_MOLS, _MMP_PAIRWISE_DELTAS
    if _MMP_INIT:
        return
    import base64 as _b64
    import json as _json
    import zlib as _zlib
    from rdkit import Chem

    raw = _json.loads(_zlib.decompress(_b64.b64decode(_NP_SUBST_BLOB)).decode("utf-8"))
    _MMP_MASSES = np.array([x[0] for x in raw], dtype=np.float64)
    _MMP_SMILES = [x[1] for x in raw]
    _MMP_COUNTS = [x[2] for x in raw]
    for smi in _MMP_SMILES:
        m = Chem.MolFromSmiles(smi)
        if m:
            _MMP_MOLS[smi] = m

    # Compute pairwise deltas for top 300 substituents for combo_masses reachability
    top_masses = _MMP_MASSES[:300]
    p_diffs = (top_masses[:, None] - top_masses[None, :]).ravel()
    _MMP_PAIRWISE_DELTAS = np.unique(np.round(p_diffs, 5)).astype(np.float64)
    _MMP_INIT = True


def combo_masses(max_steps: int = 2) -> np.ndarray:
    """Sorted unique mass deltas reachable by up to `max_steps` transform applications
    and natural product matched molecular pair substitutions."""
    if max_steps not in _MASSES:
        if max_steps not in _COMBOS:
            _COMBOS[max_steps] = _combos(max_steps)
        _init_mmp()
        smarts_masses = [m for _, m in _COMBOS[max_steps]]
        all_masses = np.unique(np.round(np.concatenate([smarts_masses, _MMP_PAIRWISE_DELTAS]), 5))
        _MASSES[max_steps] = np.sort(all_masses.astype(np.float64))
    return _MASSES[max_steps]


def apply_transform(mol, name, max_products=64):
    from rdkit import Chem
    rxn = _rxn(name)
    out = []
    try:
        prods = rxn.RunReactants((mol,))
    except Exception:
        return out
    seen = set()
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m)
            s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(m)
        if len(out) >= max_products:
            break
    return out


def _join_at_dummies(core, repl):
    from rdkit import Chem
    combo = Chem.RWMol(Chem.CombineMols(core, repl))
    dummies = [atom.GetIdx() for atom in combo.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    d1, d2 = dummies
    n1_atoms = combo.GetAtomWithIdx(d1).GetNeighbors()
    n2_atoms = combo.GetAtomWithIdx(d2).GetNeighbors()
    if not n1_atoms or not n2_atoms:
        return None
    n1 = n1_atoms[0].GetIdx()
    n2 = n2_atoms[0].GetIdx()
    combo.AddBond(n1, n2, Chem.BondType.SINGLE)
    for d in sorted(dummies, reverse=True):
        combo.RemoveAtom(d)
    try:
        m = combo.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def _derive_np_mmp(mol, smiles: str, delta: float, tol: float = 0.003, max_candidates: int = 50) -> list:
    import bisect
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMMPA
    _init_mmp()

    try:
        frags = rdMMPA.FragmentMol(mol, maxCuts=1, maxCutBonds=20)
    except Exception:
        return []

    cands = {{}}
    for _, f in frags:
        parts = Chem.MolToSmiles(f).split(".")
        if len(parts) != 2:
            continue
        for p1, p2 in [(parts[0], parts[1]), (parts[1], parts[0])]:
            m_p1 = Chem.MolFromSmiles(p1.replace("[*:1]", "[H]").replace("[*:2]", "[H]"))
            if not m_p1:
                continue
            m_s1 = Descriptors.ExactMolWt(m_p1) - 1.007825032
            m_target = m_s1 + delta
            if m_target < 0.5:
                continue
            l = bisect.bisect_left(_MMP_MASSES, m_target - tol)
            r = bisect.bisect_right(_MMP_MASSES, m_target + tol)
            if r <= l:
                continue
            core_mol = Chem.MolFromSmiles(p2)
            if not core_mol:
                continue
            for i in range(l, r):
                subst_smi = _MMP_SMILES[i]
                repl_mol = _MMP_MOLS.get(subst_smi)
                if not repl_mol:
                    continue
                mut = _join_at_dummies(core_mol, repl_mol)
                if not mut:
                    continue
                s_out = Chem.MolToSmiles(mut)
                if s_out != smiles and s_out not in cands:
                    cands[s_out] = _MMP_COUNTS[i]
                if len(cands) >= max_candidates:
                    break
            if len(cands) >= max_candidates:
                break
        if len(cands) >= max_candidates:
            break

    # Sort by natural occurrence count descending
    sorted_smi = sorted(cands.keys(), key=lambda k: cands[k], reverse=True)
    return sorted_smi[:max_candidates]


def derive(smiles: str, delta: float, tol: float = 0.003, max_steps: int = 2, max_per_analog: int = 300,
           allow_isomerisation: bool = True, budget: int = 800) -> List[str]:
    """Return derivative SMILES of `smiles` whose mass differs by ~delta.
    Applies both enzymatic reaction SMARTS and data-driven NP-MMP substitutions."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    out = {{}}

    # 1. Enzymatic Reaction SMARTS
    combos = matching_transforms(delta, tol, max_steps)
    if abs(delta) < tol and not allow_isomerisation:
        combos = []

    for combo in combos:
        mols = [mol]
        for depth, name in enumerate(combo):
            nxt = []
            for m in mols[:24]:
                nxt.extend(apply_transform(m, name, max_products=32 if depth == 0 else 16))
                budget -= 1
                if budget <= 0:
                    break
            mols = nxt
            if not mols or budget <= 0:
                break
        for m in mols:
            s = Chem.MolToSmiles(m)
            if s != smiles and s not in out:
                out[s] = combo
        if len(out) >= max_per_analog or budget <= 0:
            break

    # 2. Data-Driven NP-MMP (Mini-CReM) Substitutions
    if len(out) < max_per_analog:
        rem_budget = max_per_analog - len(out)
        mmp_cands = _derive_np_mmp(mol, smiles, delta, tol=tol, max_candidates=rem_budget)
        for s_mmp in mmp_cands:
            if s_mmp != smiles and s_mmp not in out:
                out[s_mmp] = ("np_mmp",)

    return list(out.keys())[:max_per_analog]
'''
    return header_and_smarts + hybrid_code


def main():
    code = generate_derive_code()
    for p in TARGET_PATHS:
        if p.parent.exists():
            p.write_text(code, encoding="utf-8")
            print(f"Updated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
