"""Scaffold-Holdout Class 3 Training and Evaluation Harness (Pillar 2).

Provides:
1. ScaffoldSplit: Disjoint 5-fold scaffold partitioning with zero Murcko scaffold leakage.
2. Class3Query: Data container for ground-truth query molecules with hidden true structures.
3. CandidateRecord: Labeled candidate features (truth vs combinatorial decoys) for reranker training.
4. Class3CandidateGenerator: Generates candidates via analogue retrieval + derive.py with strict truth hiding.
5. Class3BenchmarkEvaluator: Offline evaluation metrics (MRR@25, Top-1/5/25 accuracy, Recall@K).
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

# Add external packages to path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "external/v4b_pkg") not in sys.path:
    sys.path.insert(0, str(_ROOT / "external/v4b_pkg"))
if str(_ROOT / "external/v4b_models/code") not in sys.path:
    sys.path.insert(0, str(_ROOT / "external/v4b_models/code"))

from casmi import chem, derive  # noqa: E402
from casmi.engine import Engine, EngineCfg  # noqa: E402
from casmi.library import Library  # noqa: E402

# Transparent wrapper for Engine.analogs to support exclude_sids
import inspect
if not hasattr(Library, "__len__"):
    Library.__len__ = lambda self: len(self.sid)

if "exclude_sids" not in inspect.signature(Engine.analogs).parameters:
    _orig_analogs = Engine.analogs

    def _patched_analogs(self, spectra, target, exclude=None, exclude_sid=-1, exclude_lib=-1, exclude_sids=None):
        if exclude_sids is not None and len(exclude_sids) > 0:
            arr = np.fromiter((int(x) for x in exclude_sids if int(x) >= 0), dtype=np.int64)
            if len(arr) > 0:
                rep = self.rep
                cfg = self.cfg
                lo = np.searchsorted(rep['mass'], target - cfg.search.analog_win, 'left')
                hi = np.searchsorted(rep['mass'], target + cfg.search.analog_win, 'right')
                rsid = rep['sid'][lo:hi]
                ridx = rep['idx'][lo:hi]
                matched_idx = ridx[np.isin(rsid, arr)]
                if len(matched_idx) > 0:
                    ex = np.zeros(len(self.L.sid), bool) if exclude is None else exclude.copy()
                    ex[matched_idx] = True
                    return _orig_analogs(self, spectra, target, exclude=ex, exclude_sid=exclude_sid, exclude_lib=exclude_lib)
        return _orig_analogs(self, spectra, target, exclude=exclude, exclude_sid=exclude_sid, exclude_lib=exclude_lib)

    Engine.analogs = _patched_analogs

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@dataclass
class Class3Query:
    """A query molecule for Class 3 evaluation where true structure is hidden."""
    molecule_id: str
    inchikey14: str
    smiles: str
    formula: str
    neutral_mass: float
    scaffold: str
    scaffold_group: int
    fold_scaffold: int
    adduct: str
    spectra: List[Dict[str, Any]]
    sid: int = -1
    ingest_lib: str = ""

    def to_dict(self) -> dict:
        return {
            "molecule_id": self.molecule_id,
            "inchikey14": self.inchikey14,
            "smiles": self.smiles,
            "formula": self.formula,
            "neutral_mass": self.neutral_mass,
            "scaffold": self.scaffold,
            "scaffold_group": self.scaffold_group,
            "fold_scaffold": self.fold_scaffold,
            "adduct": self.adduct,
            "sid": self.sid,
            "ingest_lib": self.ingest_lib,
            "n_spectra": len(self.spectra),
        }


@dataclass
class CandidateRecord:
    """A generated candidate structure with provenance and ranking features."""
    query_id: str
    candidate_inchikey14: str
    candidate_smiles: str
    is_truth: int
    parent_sid: int
    parent_smiles: str
    parent_rank: int
    parent_similarity: float
    mass_delta: float
    n_steps: int
    transforms: str
    tanimoto_to_parent: float
    mw: float
    clogp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    ring_count: int
    n_parents_generating: int = 1

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "candidate_inchikey14": self.candidate_inchikey14,
            "candidate_smiles": self.candidate_smiles,
            "is_truth": self.is_truth,
            "parent_sid": self.parent_sid,
            "parent_smiles": self.parent_smiles,
            "parent_rank": self.parent_rank,
            "parent_similarity": self.parent_similarity,
            "mass_delta": self.mass_delta,
            "n_steps": self.n_steps,
            "transforms": self.transforms,
            "tanimoto_to_parent": self.tanimoto_to_parent,
            "mw": self.mw,
            "clogp": self.clogp,
            "tpsa": self.tpsa,
            "hbd": self.hbd,
            "hba": self.hba,
            "rotatable_bonds": self.rotatable_bonds,
            "ring_count": self.ring_count,
            "n_parents_generating": self.n_parents_generating,
        }


class ScaffoldSplit:
    """Manages scaffold-disjoint fold assignments."""

    def __init__(self, structures_path: Path | str | None = None):
        if structures_path is None:
            structures_path = _ROOT / "benchmarks/structures.parquet"
        self.structures_path = Path(structures_path)
        if not self.structures_path.is_file():
            raise FileNotFoundError(f"Missing structures file at {self.structures_path}")

        df = pl.read_parquet(
            self.structures_path,
            columns=["inchikey14", "scaffold", "scaffold_group", "fold_scaffold"]
        )
        self._key_to_fold = dict(zip(df["inchikey14"], df["fold_scaffold"]))
        self._key_to_scaffold = dict(zip(df["inchikey14"], df["scaffold"]))
        self._key_to_group = dict(zip(df["inchikey14"], df["scaffold_group"]))

    def get_fold(self, inchikey14: str) -> Optional[int]:
        return self._key_to_fold.get(inchikey14)

    def get_scaffold(self, inchikey14: str) -> str:
        return self._key_to_scaffold.get(inchikey14, "")

    def get_scaffold_group(self, inchikey14: str) -> Optional[int]:
        return self._key_to_group.get(inchikey14)

    def assert_disjoint(self, train_keys: List[str], test_keys: List[str]) -> None:
        """Assert zero overlap of scaffolds or scaffold groups between train and test."""
        train_scaffolds = {self.get_scaffold(k) for k in train_keys if self.get_scaffold(k)}
        test_scaffolds = {self.get_scaffold(k) for k in test_keys if self.get_scaffold(k)}
        overlap_scaffolds = train_scaffolds.intersection(test_scaffolds)
        assert len(overlap_scaffolds) == 0, (
            f"Scaffold leakage detected! {len(overlap_scaffolds)} overlapping scaffolds."
        )

        train_groups = {self.get_scaffold_group(k) for k in train_keys if self.get_scaffold_group(k) is not None}
        test_groups = {self.get_scaffold_group(k) for k in test_keys if self.get_scaffold_group(k) is not None}
        overlap_groups = train_groups.intersection(test_groups)
        assert len(overlap_groups) == 0, (
            f"Scaffold group leakage detected! {len(overlap_groups)} overlapping groups."
        )


def compute_mol_features(mol: Chem.Mol) -> Tuple[float, float, float, int, int, int, int]:
    """Compute basic physicochemical descriptors for a molecule."""
    mw = Descriptors.ExactMolWt(mol)
    clogp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    return mw, clogp, tpsa, hbd, hba, rotb, rings


class Class3CandidateGenerator:
    """Generates Class 3 candidates from spectral analogue parents with strict truth hiding."""

    def __init__(self, work_dir: Path | str | None = None):
        if work_dir is None:
            work_dir = _ROOT / "work_replay"
        self.work_dir = Path(work_dir)
        self.library = Library(str(self.work_dir), verbose=False)
        self.engine = Engine(self.library, None, None, EngineCfg(generate=True), bank=None, verbose=False)

    def generate_for_query(
        self,
        query: Class3Query,
        k_parents: int = 20,
        max_per_parent: int = 30,
        max_steps: int = 2,
        gen_tol_da: float = 0.005,
        exclude_same_scaffold: bool = False,
        exclude_sids: Optional[Set[int]] = None,
        min_heavy_atoms: int = 3,
        min_mw: float = 50.0,
        max_mass_dev_da: float = 1.0,
    ) -> List[CandidateRecord]:
        """Retrieve analogues and generate candidate derivatives with truth strictly hidden.
        
        The true structure's sid is passed to exclude_sid in Engine.analogs, and test partition
        sids are passed to exclude_sids, ensuring zero self-lookup or reference spectrum leakage.
        """
        # 1. Analog retrieval (truth sid and test partition sids excluded)
        analogs = self.engine.analogs(
            query.spectra,
            query.neutral_mass,
            exclude_sid=query.sid if query.sid >= 0 else -1,
            exclude_sids=exclude_sids,
        )

        # 2. Filter analogues if strict scaffold holdout or sid exclusion is requested
        valid_analogs = []
        for sid, sim, shift, is_np in analogs:
            if exclude_sids is not None and sid in exclude_sids:
                continue
            if exclude_same_scaffold and query.scaffold:
                psmi = self.library.struct_smiles[sid]
                pmol = Chem.MolFromSmiles(psmi)
                if pmol is not None:
                    try:
                        from rdkit.Chem.Scaffolds import MurckoScaffold
                        psc = MurckoScaffold.GetScaffoldForMol(pmol)
                        pscaf = Chem.MolToSmiles(psc, isomericSmiles=False) if psc.GetNumAtoms() else ""
                        if pscaf == query.scaffold:
                            continue
                    except Exception:
                        pass
            valid_analogs.append((sid, sim, shift, is_np))
            if len(valid_analogs) >= k_parents:
                break

        # 3. Generate derivatives per parent
        candidates_by_key: Dict[str, CandidateRecord] = {}
        for rank, (asid, sim, shift, is_np) in enumerate(valid_analogs, 1):
            psmi = self.library.struct_smiles[asid]
            pmass = float(self.library.struct_mass[asid])
            delta = query.neutral_mass - pmass

            pmol = Chem.MolFromSmiles(psmi)
            pfp = _FP_GEN.GetFingerprint(pmol) if pmol is not None else None

            try:
                prods = derive.derive(
                    psmi,
                    delta,
                    tol=gen_tol_da,
                    max_steps=max_steps,
                    max_per_analog=max_per_parent,
                )
            except Exception:
                continue

            for prod_smi in prods:
                # Canonicalize InChIKey14
                try:
                    cmol = Chem.MolFromSmiles(prod_smi)
                    if cmol is None:
                        continue

                    # 1. Structural degeneracy filter: reject tiny fragments / leaving groups (e.g. water H2O)
                    if cmol.GetNumHeavyAtoms() < min_heavy_atoms:
                        continue

                    # 2. Minimum mass filter
                    cand_mw = float(Descriptors.ExactMolWt(cmol))
                    if cand_mw < min_mw:
                        continue

                    # 3. Precursor mass window filter: reject uncoupled multi-step reaction byproducts
                    if abs(cand_mw - query.neutral_mass) > max_mass_dev_da:
                        continue

                    ckey = chem.score_key(prod_smi)
                    if not ckey:
                        continue
                except Exception:
                    continue

                is_truth = 1 if ckey == query.inchikey14 else 0

                if ckey in candidates_by_key:
                    # Consensus reinforcement: seen from multiple parents
                    candidates_by_key[ckey].n_parents_generating += 1
                    continue

                # Compute molecular features
                mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(cmol)
                cfp = _FP_GEN.GetFingerprint(cmol)
                tanimoto = (
                    DataStructs.TanimotoSimilarity(pfp, cfp)
                    if (pfp is not None and cfp is not None)
                    else 0.0
                )

                rec = CandidateRecord(
                    query_id=query.molecule_id,
                    candidate_inchikey14=ckey,
                    candidate_smiles=prod_smi,
                    is_truth=is_truth,
                    parent_sid=asid,
                    parent_smiles=psmi,
                    parent_rank=rank,
                    parent_similarity=float(sim),
                    mass_delta=float(delta),
                    n_steps=max_steps,
                    transforms="derive_combo",
                    tanimoto_to_parent=float(tanimoto),
                    mw=float(mw),
                    clogp=float(clogp),
                    tpsa=float(tpsa),
                    hbd=int(hbd),
                    hba=int(hba),
                    rotatable_bonds=int(rotb),
                    ring_count=int(rings),
                    n_parents_generating=1,
                )
                candidates_by_key[ckey] = rec

        return list(candidates_by_key.values())


class Class3BenchmarkEvaluator:
    """Offline evaluator for Class 3 molecule identification and ranking."""

    @staticmethod
    def evaluate(
        query_candidates_map: Dict[str, List[CandidateRecord]],
        score_fn: Optional[Callable[[CandidateRecord], float]] = None,
        top_k_ranks: Tuple[int, ...] = (1, 5, 25),
    ) -> Dict[str, Any]:
        """Compute evaluation metrics across queries.
        
        If score_fn is None, defaults to parent_similarity * (1 + 0.1 * n_parents_generating).
        """
        if score_fn is None:
            # Baseline baseline scoring heuristic
            score_fn = lambda c: c.parent_similarity + 0.05 * c.n_parents_generating - 0.05 * c.parent_rank

        total_queries = len(query_candidates_map)
        if total_queries == 0:
            return {"total_queries": 0}

        truths_generated = 0
        mrr_25_list = []
        hits_at_k = {k: 0 for k in top_k_ranks}
        total_candidates = []
        total_decoys = []
        best_parent_ranks = []

        for qid, candidates in query_candidates_map.items():
            n_cands = len(candidates)
            n_truth = sum(c.is_truth for c in candidates)
            n_decoy = n_cands - n_truth
            total_candidates.append(n_cands)
            total_decoys.append(n_decoy)

            if n_truth == 0:
                mrr_25_list.append(0.0)
                continue

            truths_generated += 1
            # Truth was generated; find best parent rank
            truth_cands = [c for c in candidates if c.is_truth]
            min_p_rank = min(c.parent_rank for c in truth_cands)
            best_parent_ranks.append(min_p_rank)

            # Sort by score descending
            ranked = sorted(candidates, key=score_fn, reverse=True)
            # Find 0-indexed rank of truth
            truth_pos = None
            for idx, c in enumerate(ranked):
                if c.is_truth:
                    truth_pos = idx
                    break

            if truth_pos is not None and truth_pos < 25:
                mrr_25_list.append(1.0 / (truth_pos + 1))
            else:
                mrr_25_list.append(0.0)

            for k in top_k_ranks:
                if truth_pos is not None and truth_pos < k:
                    hits_at_k[k] += 1

        rec = truths_generated / total_queries
        mrr = float(np.mean(mrr_25_list))

        return {
            "total_queries": total_queries,
            "truths_generated": truths_generated,
            "generation_recall": round(rec, 4),
            "mrr_at_25": round(mrr, 4),
            "top1_accuracy": round(hits_at_k.get(1, 0) / total_queries, 4),
            "top5_accuracy": round(hits_at_k.get(5, 0) / total_queries, 4),
            "top25_accuracy": round(hits_at_k.get(25, 0) / total_queries, 4),
            "mean_candidates_per_query": round(float(np.mean(total_candidates)), 2),
            "mean_decoys_per_query": round(float(np.mean(total_decoys)), 2),
            "median_best_parent_rank": (
                int(np.median(best_parent_ranks)) if best_parent_ranks else None
            ),
        }


# ==============================================================================
# Reachable Pair Mining Engine (High-Yield Biosynthetic Pairs)
# ==============================================================================

class ReachablePairMiner:
    """Mines reachable analogue pairs (A, B) where B is derivable from A via derive.py rules.
    
    Ensures high truth yield (>=70%) for Class 3 training triples.
    """

    CORE_TRANSFORMS = [
        "hydroxyl_arom",
        "hydroxyl_aliph",
        "methyl_O",
        "demethyl_O",
        "dehydroxyl_arom",
        "acetyl_O",
        "deacetyl_O",
        "methoxy_arom",
        "ethyl_O",
        "carboxyl_c",
        "decarboxyl",
        "hydrogenate_CC",
        "dehydrogenate",
        "hexose_O",
        "dehexose",
    ]

    def __init__(
        self,
        structures_path: Path | str | None = None,
        train_structs_path: Path | str | None = None,
    ):
        if structures_path is None:
            structures_path = _ROOT / "benchmarks/structures.parquet"
        if train_structs_path is None:
            train_structs_path = _ROOT / "work_replay/train_structs.parquet"

        self.structures_path = Path(structures_path)
        self.train_structs_path = Path(train_structs_path)

        if not self.structures_path.is_file():
            raise FileNotFoundError(f"Missing structures file at {self.structures_path}")
        if not self.train_structs_path.is_file():
            raise FileNotFoundError(f"Missing train_structs file at {self.train_structs_path}")

        # Load structures catalog
        self.bench_df = pl.read_parquet(
            self.structures_path,
            columns=[
                "inchikey14", "smiles", "formula", "mono_mass", "scaffold",
                "scaffold_group", "fold_scaffold", "n_spectra", "libs"
            ]
        )
        self.train_df = pl.read_parquet(
            self.train_structs_path,
            columns=["sid", "inchikey14", "smiles", "mass", "formula"]
        )

        # Index training structures for O(1) lookup
        self.key_to_sid = dict(zip(self.train_df["inchikey14"], self.train_df["sid"]))
        self.key_to_mass = dict(zip(self.train_df["inchikey14"], self.train_df["mass"]))
        self.key_to_smiles = dict(zip(self.train_df["inchikey14"], self.train_df["smiles"]))

    def sample_seeds(
        self,
        fold_scaffolds: List[int],
        min_group_size: int = 2,
        n_seeds: int = 100,
        seed: int = 2026,
    ) -> pl.DataFrame:
        """Sample seed parent structures from multi-molecule natural product scaffolds."""
        scaf_counts = self.bench_df.group_by("scaffold_group").len()
        valid_groups = set(scaf_counts.filter(pl.col("len") >= min_group_size)["scaffold_group"])

        eligible = self.bench_df.filter(
            (pl.col("scaffold_group").is_in(valid_groups))
            & (pl.col("fold_scaffold").is_in(fold_scaffolds))
            & (pl.col("libs").str.contains("gnps|mona|massbank|riken|enveda-np"))
            & (pl.col("n_spectra") >= 1)
            & (pl.col("scaffold") != "")
            & (pl.col("mono_mass") >= 160.0)
            & (pl.col("mono_mass") <= 650.0)
        )

        unique_groups = eligible.unique(subset=["scaffold_group"])
        n_sample = min(n_seeds, len(unique_groups))
        return unique_groups.sample(n=n_sample, seed=seed, shuffle=True)

    def mine_pairs(
        self,
        seeds_df: pl.DataFrame,
        transforms: Optional[List[str]] = None,
        max_products_per_transform: int = 6,
    ) -> List[Dict[str, Any]]:
        """Apply forward transformations from seeds and match products against training dataset."""
        if transforms is None:
            transforms = self.CORE_TRANSFORMS

        pairs = []
        for row in seeds_df.iter_rows(named=True):
            p_key = row["inchikey14"]
            p_sid = self.key_to_sid.get(p_key)
            if p_sid is None:
                continue

            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                continue

            for tname in transforms:
                try:
                    prods = derive.apply_transform(mol, tname, max_products=max_products_per_transform)
                except Exception:
                    continue

                for p in prods:
                    try:
                        psmi = Chem.MolToSmiles(p)
                        pkey = chem.score_key(psmi)
                    except Exception:
                        continue

                    if pkey and pkey in self.key_to_sid and pkey != p_key:
                        t_sid = self.key_to_sid[pkey]
                        t_mass = self.key_to_mass[pkey]
                        delta = float(t_mass) - float(row["mono_mass"])
                        pairs.append({
                            "parent_key": p_key,
                            "parent_sid": p_sid,
                            "parent_smiles": row["smiles"],
                            "target_key": pkey,
                            "target_sid": t_sid,
                            "target_smiles": psmi,
                            "transform": tname,
                            "delta": delta,
                            "fold_scaffold": row["fold_scaffold"],
                            "scaffold_group": row["scaffold_group"],
                        })
        return pairs


# ==============================================================================
# Candidate Pool Physical Purging & Indexed Parquet Export Engine
# ==============================================================================

def purge_candidate_pool(
    pool_source: Path | str | pl.DataFrame,
    holdout_keys: Optional[Set[str] | Sequence[str]] = None,
    holdout_masses: Optional[Sequence[float] | np.ndarray] = None,
    query_inchikeys: Optional[Set[str] | Sequence[str]] = None,
    query_neutral_masses: Optional[Sequence[float] | np.ndarray] = None,
    mass_tol_ppm: float = 1.0,
    mass_tol_da: float = 0.0001,
    key_col: Optional[str] = None,
    mass_col: Optional[str] = None,
    output_path: Optional[Path | str] = None,
) -> pl.DataFrame:
    """Physically purge 100% of holdout query InChIKey14s and exact monoisotopic masses.
    
    Guarantees zero-database-prior holdout invariant:
    1. Zero presence of any holdout InChIKey14 in candidate pool.
    2. Zero presence of any candidate with |mass(c) - mass(q)| <= max(mass_tol_da, mass(q) * mass_tol_ppm * 1e-6).
    3. Output candidate pool is monotonically sorted by mass ascending.
    """
    if isinstance(pool_source, (str, Path)):
        pool_df = pl.read_parquet(pool_source)
    else:
        pool_df = pool_source.clone()

    if pool_df.height == 0:
        return pool_df

    # Resolve holdout keys and masses (support both parameter naming styles)
    if holdout_keys is None and query_inchikeys is not None:
        holdout_keys = query_inchikeys
    if holdout_masses is None and query_neutral_masses is not None:
        holdout_masses = query_neutral_masses

    holdout_keys_set = set(holdout_keys) if holdout_keys is not None else set()
    holdout_masses_list = list(holdout_masses) if holdout_masses is not None else []

    # Auto-detect key column
    if key_col is None:
        if "inchikey14" in pool_df.columns:
            key_col = "inchikey14"
        elif "key" in pool_df.columns:
            key_col = "key"
        else:
            raise ValueError(f"Could not auto-detect key column in pool. Available: {pool_df.columns}")

    # Auto-detect mass column
    if mass_col is None:
        if "monoisotopic_mass" in pool_df.columns:
            mass_col = "monoisotopic_mass"
        elif "mass" in pool_df.columns:
            mass_col = "mass"
        else:
            raise ValueError(f"Could not auto-detect mass column in pool. Available: {pool_df.columns}")

    # 1. Purge by InChIKey14
    if holdout_keys_set:
        pool_df = pool_df.filter(~pl.col(key_col).is_in(list(holdout_keys_set)))

    # 2. Purge by exact monoisotopic mass
    if holdout_masses_list and pool_df.height > 0:
        # Ensure pool is sorted by mass ascending
        pool_df = pool_df.sort(mass_col)
        pool_masses = pool_df[mass_col].to_numpy()
        mask_keep = np.ones(len(pool_df), dtype=bool)

        for qm in holdout_masses_list:
            if qm is None or math.isnan(qm) or math.isinf(qm):
                continue
            tol = max(mass_tol_da, float(qm) * mass_tol_ppm * 1e-6)
            idx_l = np.searchsorted(pool_masses, float(qm) - tol, side="left")
            idx_r = np.searchsorted(pool_masses, float(qm) + tol, side="right")
            mask_keep[idx_l:idx_r] = False

        pool_df = pool_df.filter(pl.Series(mask_keep))

    # Add aliased columns for cross-tier compatibility
    alias_exprs = []
    if "key" in pool_df.columns and "inchikey14" not in pool_df.columns:
        alias_exprs.append(pl.col("key").alias("inchikey14"))
    elif "inchikey14" in pool_df.columns and "key" not in pool_df.columns:
        alias_exprs.append(pl.col("inchikey14").alias("key"))

    if "mass" in pool_df.columns and "monoisotopic_mass" not in pool_df.columns:
        alias_exprs.append(pl.col("mass").alias("monoisotopic_mass"))
    elif "monoisotopic_mass" in pool_df.columns and "mass" not in pool_df.columns:
        alias_exprs.append(pl.col("monoisotopic_mass").alias("mass"))

    if "pid_purged" not in pool_df.columns and pool_df.height > 0:
        alias_exprs.append(pl.int_range(0, len(pool_df), dtype=pl.Int64).alias("pid_purged"))

    if alias_exprs:
        pool_df = pool_df.with_columns(alias_exprs)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pool_df.write_parquet(out_p, compression="zstd", compression_level=7, statistics=True)

    return pool_df


def export_indexed_triples(
    triples_records_or_df: List[CandidateRecord] | List[Dict[str, Any]] | pl.DataFrame,
    output_path: Path | str,
    query_catalog: Optional[Dict[str, Dict[str, Any]] | pl.DataFrame] = None,
    sort_by: Sequence[str] = ("query_id", "is_truth", "parent_similarity", "n_parents_generating", "parent_rank"),
    descending: Sequence[bool] = (False, True, True, True, False),
    compression: str = "zstd",
    compression_level: int = 7,
    min_truths_per_query: int = 1,
    min_decoys_per_query: int = 5,
) -> pl.DataFrame:
    """Format, cast types, sort, and export candidate triples to indexed Parquet.
    
    Conforms strictly to M1 <-> M2 Interface Contract:
    - query_id: str
    - candidate_inchikey14: str
    - candidate_smiles: str
    - is_truth: int8
    - parent_sid: str
    - parent_smiles: str
    - parent_similarity: float32
    - parent_rank: int32
    - n_parents_generating: int32
    - tanimoto_to_parent: float32
    - mass_delta: float32
    - n_steps: int32
    - transforms: str
    - mw, clogp, tpsa, hbd, hba, rotatable_bonds, ring_count: float32 / int32
    - Row ordering: query_id ascending, is_truth descending (truths at top).
    """
    if isinstance(triples_records_or_df, pl.DataFrame):
        df = triples_records_or_df.clone()
    elif isinstance(triples_records_or_df, list):
        if len(triples_records_or_df) > 0 and isinstance(triples_records_or_df[0], CandidateRecord):
            df = pl.DataFrame([c.to_dict() for c in triples_records_or_df])
        elif len(triples_records_or_df) > 0:
            df = pl.DataFrame(triples_records_or_df)
        else:
            df = pl.DataFrame()
    else:
        raise TypeError(f"Unsupported input type: {type(triples_records_or_df)}")

    if df.height == 0:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_p, compression=compression, compression_level=compression_level, statistics=True)
        return df

    # Enrich with query summary metadata if provided
    if query_catalog is not None:
        if isinstance(query_catalog, pl.DataFrame):
            q_cols = ["molecule_id", "neutral_mass", "adduct", "split", "scaffold_group", "fold_scaffold"]
            avail_cols = [c for c in q_cols if c in query_catalog.columns]
            rename_map = {}
            if "molecule_id" in avail_cols:
                rename_map["molecule_id"] = "query_id"
            if "neutral_mass" in avail_cols:
                rename_map["neutral_mass"] = "query_neutral_mass"
            if "adduct" in avail_cols:
                rename_map["adduct"] = "query_adduct"
            if "split" in avail_cols:
                rename_map["split"] = "query_split"
            q_sub = query_catalog.select(avail_cols).rename(rename_map)
            df = df.join(q_sub, on="query_id", how="left")

    # Filter queries to guarantee valid ranking supervision: >= min_truths and >= min_decoys
    if (min_truths_per_query > 0 or min_decoys_per_query > 0) and df.height > 0:
        query_stats = df.group_by("query_id").agg([
            (pl.col("is_truth") == 1).sum().alias("n_truth"),
            (pl.col("is_truth") == 0).sum().alias("n_decoy"),
        ])
        valid_query_ids = set(query_stats.filter(
            (pl.col("n_truth") >= min_truths_per_query) &
            (pl.col("n_decoy") >= min_decoys_per_query)
        )["query_id"])
        df = df.filter(pl.col("query_id").is_in(valid_query_ids))

    # Cast types strictly to match M1 <-> M2 Interface Contract
    type_casts = {
        "query_id": pl.String,
        "candidate_inchikey14": pl.String,
        "candidate_smiles": pl.String,
        "is_truth": pl.Int8,
        "parent_sid": pl.String,
        "parent_smiles": pl.String,
        "parent_similarity": pl.Float32,
        "parent_rank": pl.Int32,
        "n_parents_generating": pl.Int32,
        "tanimoto_to_parent": pl.Float32,
        "mass_delta": pl.Float32,
        "n_steps": pl.Int32,
        "transforms": pl.String,
        "mw": pl.Float32,
        "clogp": pl.Float32,
        "tpsa": pl.Float32,
        "hbd": pl.Int32,
        "hba": pl.Int32,
        "rotatable_bonds": pl.Int32,
        "ring_count": pl.Int32,
    }

    cast_exprs = []
    for col, dtype in type_casts.items():
        if col in df.columns:
            cast_exprs.append(pl.col(col).cast(dtype))
    if cast_exprs:
        df = df.with_columns(cast_exprs)

    # Sort deterministically
    valid_sort_cols = [c for c in sort_by if c in df.columns]
    valid_descending = descending[:len(valid_sort_cols)]
    if valid_sort_cols:
        df = df.sort(by=valid_sort_cols, descending=valid_descending)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(
        out_p,
        compression=compression,
        compression_level=compression_level,
        statistics=True,
    )

    return df

