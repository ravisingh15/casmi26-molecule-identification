"""Class 3 Candidate Ranker & Inference Interface.

Provides:
- Class3Ranker: High-level ranker loading artifacts and scoring candidate sets.
- score_candidates: Official interface contract conforming to PROJECT.md § Interface Contracts:
    def score_candidates(
        query_meta: dict,
        query_spectrum: dict, # {'mz': np.ndarray, 'it': np.ndarray, 'prec': float, 'mode': int, 'adduct': str}
        candidates_df: pl.DataFrame or list[dict]
    ) -> np.ndarray: # 1D array of float32 scores corresponding to each candidate
- rank_candidates: Returns top <= 25 candidate SMILES or keys, deduplicated.
- extract_candidate_features: Polyglot schema adapter converting triples, benchmark,
  or raw SMILES candidates into aligned feature matrices with graceful default imputation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import polars as pl
from rdkit import Chem

from casmi26 import frag_rescore
from casmi26.class3_harness import compute_mol_features
from casmi26.paths import ARTIFACTS_DIR, REPO_ROOT

DEFAULT_ARTIFACT_DIR = ARTIFACTS_DIR / "class3_ranker"

# Column aliases for robust multi-schema ingestion
CANDIDATE_ALIASES: Dict[str, List[str]] = {
    "parent_similarity": ["parent_similarity", "ranker_score", "fpnet_score", "similarity", "lib_max", "score"],
    "parent_rank": ["parent_rank", "rank", "tier_row"],
    "n_parents_generating": ["n_parents_generating", "parents_generating", "n_parents"],
    "tanimoto_to_parent": ["tanimoto_to_parent", "fp_tanimoto", "tanimoto"],
    "mass_delta": ["mass_delta", "delta_mass", "delta_mz"],
    "n_steps": ["n_steps", "steps"],
    "popularity": ["popularity", "pop"],
    "candidate_smiles": ["candidate_smiles", "smiles", "canonical_smiles", "mol_smiles"],
    "candidate_key": ["candidate_inchikey14", "candidate_key", "inchikey14", "key", "scorer_key", "molecule"],
}

DEFAULT_FEATURE_NAMES = [
    "parent_similarity",
    "parent_rank",
    "n_parents_generating",
    "tanimoto_to_parent",
    "mass_delta",
    "n_steps",
    "mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "frag_score",
    "popularity",
]

DEFAULT_FEATURE_DEFAULTS: Dict[str, float] = {
    "parent_similarity": 0.0,
    "parent_rank": 1.0,
    "n_parents_generating": 1.0,
    "tanimoto_to_parent": 0.5,
    "mass_delta": 0.0,
    "n_steps": 1.0,
    "mw": 350.0,
    "clogp": 2.5,
    "tpsa": 70.0,
    "hbd": 2.0,
    "hba": 4.0,
    "rotatable_bonds": 4.0,
    "ring_count": 3.0,
    "frag_score": 0.0,
    "physics_score": 0.0,
    "frag_score_norm": 0.5,
    "physics_score_norm": 0.5,
    "neural_score": -10.0,
    "neural_score_norm": 0.5,
    "popularity": 0.0,
}

_SANPIER_SCORER: Any = None


def get_sanpier_scorer() -> Any:
    """Retrieve or lazily initialize external/sanpier_full neural scorer."""
    global _SANPIER_SCORER
    if _SANPIER_SCORER is False:
        return None
    if _SANPIER_SCORER is None:
        bundle_dir = REPO_ROOT / "external" / "sanpier_full"
        checkpoint_path = bundle_dir / "final_model.pt"
        if bundle_dir.is_dir() and checkpoint_path.is_file():
            try:
                if str(bundle_dir) not in sys.path:
                    sys.path.insert(0, str(bundle_dir))
                from inference import Scorer  # type: ignore
                _SANPIER_SCORER = Scorer(bundle_dir, checkpoint="final_model.pt")
            except Exception:
                _SANPIER_SCORER = False
        else:
            _SANPIER_SCORER = False
    return _SANPIER_SCORER if _SANPIER_SCORER is not False else None


def compute_neural_scores(
    query_spectrum: Optional[Dict[str, Any]],
    smiles_list: List[Optional[str]],
    default_val: float = -10.0,
) -> np.ndarray:
    """Compute neural cross-modal scores via external/sanpier_full with graceful fallback."""
    n = len(smiles_list)
    out = np.full(n, default_val, dtype=np.float32)
    if query_spectrum is None or n == 0:
        return out
    scorer = get_sanpier_scorer()
    if scorer is None:
        return out

    mz = query_spectrum.get("mz") if "mz" in query_spectrum else query_spectrum.get("mzs", np.array([], dtype=np.float64))
    it = query_spectrum.get("it") if "it" in query_spectrum else query_spectrum.get("intensities", np.array([], dtype=np.float64))
    if len(mz) == 0 or len(it) == 0:
        return out

    prec = query_spectrum.get("prec") if "prec" in query_spectrum else query_spectrum.get("precursor_mz", 0.0)
    adduct = query_spectrum.get("adduct", "[M+H]+")
    mode = query_spectrum.get("mode") if "mode" in query_spectrum else query_spectrum.get("ionization_mode", 1)
    ce = query_spectrum.get("collision_energy", None)

    spec_dict = {
        "mzs": np.asarray(mz, dtype=np.float64),
        "intensities": np.asarray(it, dtype=np.float64),
        "precursor_mz": float(prec),
        "adduct": str(adduct),
        "ionization_mode": mode,
        "collision_energy": ce,
    }
    clean_smiles = [s if (s and isinstance(s, str)) else "" for s in smiles_list]
    try:
        raw_scores = scorer.score_candidates([spec_dict], clean_smiles)
        for i, sc in enumerate(raw_scores):
            if np.isfinite(sc):
                out[i] = float(sc)
    except Exception:
        pass
    return out


def compute_physics_scores(
    query_spectrum: Optional[Dict[str, Any]],
    smiles_list: List[Optional[str]],
    default_val: float = 0.0,
) -> np.ndarray:
    """Compute MetFrag-lite physics fragment match share via frag_rescore."""
    n = len(smiles_list)
    out = np.full(n, default_val, dtype=np.float32)
    if query_spectrum is None or n == 0:
        return out

    mz = query_spectrum.get("mz") if "mz" in query_spectrum else query_spectrum.get("mzs", np.array([], dtype=np.float64))
    it = query_spectrum.get("it") if "it" in query_spectrum else query_spectrum.get("intensities", np.array([], dtype=np.float64))
    if len(mz) == 0 or len(it) == 0:
        return out

    prec = query_spectrum.get("prec") if "prec" in query_spectrum else query_spectrum.get("precursor_mz", 0.0)
    adduct = query_spectrum.get("adduct", "[M+H]+")
    mode = query_spectrum.get("mode") if "mode" in query_spectrum else query_spectrum.get("ionization_mode", 1)
    mode_val = 1 if str(mode).lower() in ("positive", "pos", "1", "+") else -1 if str(mode).lower() in ("negative", "neg", "-1", "-") else 1

    spec_dict = {
        "mz": np.asarray(mz, dtype=np.float64),
        "it": np.asarray(it, dtype=np.float64),
        "prec": float(prec),
        "adduct": str(adduct),
        "mode": int(mode_val),
    }
    clean_smiles = [s if (s and isinstance(s, str)) else "" for s in smiles_list]
    try:
        raw_scores = frag_rescore.score_molecule([spec_dict], clean_smiles)
        for i, sc in enumerate(raw_scores):
            if sc is not None and np.isfinite(sc):
                out[i] = float(sc)
    except Exception:
        pass
    return out


def min_max_normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize 1D array to [0, 1] range; handles zero variance gracefully."""
    if len(arr) <= 1:
        return np.full_like(arr, 0.5)
    mi = float(np.min(arr))
    ma = float(np.max(arr))
    if ma - mi > 1e-6:
        return (arr - mi) / (ma - mi)
    return np.full_like(arr, 0.5)


def normalize_candidates_table(
    candidates_input: Union[pl.DataFrame, Sequence[Dict[str, Any]], Any]
) -> pl.DataFrame:
    """Normalize input candidates (polars, pandas, or list of dicts) into a polars DataFrame."""
    if isinstance(candidates_input, pl.DataFrame):
        return candidates_input
    if isinstance(candidates_input, list):
        if len(candidates_input) == 0:
            return pl.DataFrame()
        return pl.DataFrame(candidates_input)
    if hasattr(candidates_input, "to_pandas") and not hasattr(candidates_input, "schema"):
        # PyArrow table
        return pl.from_arrow(candidates_input)
    if hasattr(candidates_input, "iloc"):
        # Pandas DataFrame
        return pl.from_pandas(candidates_input)
    # Fallback attempt
    return pl.DataFrame(candidates_input)


def extract_candidate_features(
    query_meta: Dict[str, Any],
    query_spectrum: Optional[Dict[str, Any]],
    candidates_df: pl.DataFrame,
    feature_names: List[str],
    feature_defaults: Optional[Dict[str, float]] = None,
    compute_physics: bool = True,
    compute_neural: bool = False,
) -> np.ndarray:
    """Extract and align candidate features across any supported candidate schema.
    
    Supports:
    - Curated triples (data/curated/class3_training_triples.parquet)
    - Benchmark main candidates (benchmarks/main_candidates.parquet)
    - Benchmark PubChem candidates (benchmarks/pubchem_candidates.parquet)
    - Raw candidate dicts with SMILES
    
    Missing features are imputed using feature_defaults to preserve monotonic ranking.
    """
    n_candidates = len(candidates_df)
    n_features = len(feature_names)
    if n_candidates == 0:
        return np.empty((0, n_features), dtype=np.float32)

    defaults = dict(DEFAULT_FEATURE_DEFAULTS)
    if feature_defaults:
        defaults.update(feature_defaults)

    X = np.empty((n_candidates, n_features), dtype=np.float32)

    # Resolve candidate SMILES column
    smiles_col = next((c for c in CANDIDATE_ALIASES["candidate_smiles"] if c in candidates_df.columns), None)
    smiles_list = candidates_df[smiles_col].to_list() if smiles_col else [None] * n_candidates

    # Dynamic MetFrag-lite physics fragment rescoring
    frag_scores = None
    needs_frag = any(f in ("frag_score", "physics_score", "frag_score_norm", "physics_score_norm") for f in feature_names)
    if (compute_physics or needs_frag) and smiles_col and query_spectrum is not None:
        frag_scores = compute_physics_scores(query_spectrum, smiles_list, defaults.get("frag_score", 0.0))

    # Dynamic neural cross-modal scoring
    neural_scores = None
    needs_neural = any(f in ("neural_score", "neural_score_norm") for f in feature_names)
    if (compute_neural or needs_neural) and smiles_col and query_spectrum is not None:
        neural_scores = compute_neural_scores(query_spectrum, smiles_list, defaults.get("neural_score", -10.0))

    # Pre-parse RDKit descriptors if SMILES available and physicochemical features requested
    phys_features_cache: Dict[str, List[float]] = {}
    phys_keys = ["mw", "clogp", "tpsa", "hbd", "hba", "rotatable_bonds", "ring_count"]
    needs_phys = any((k in feature_names and k not in candidates_df.columns) for k in phys_keys)
    if needs_phys and smiles_col:
        for k in phys_keys:
            phys_features_cache[k] = []
        for s in smiles_list:
            if s and isinstance(s, str):
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    p_vals = compute_mol_features(mol)
                    phys_features_cache["mw"].append(p_vals[0])
                    phys_features_cache["clogp"].append(p_vals[1])
                    phys_features_cache["tpsa"].append(p_vals[2])
                    phys_features_cache["hbd"].append(float(p_vals[3]))
                    phys_features_cache["hba"].append(float(p_vals[4]))
                    phys_features_cache["rotatable_bonds"].append(float(p_vals[5]))
                    phys_features_cache["ring_count"].append(float(p_vals[6]))
                else:
                    for k in phys_keys:
                        phys_features_cache[k].append(defaults.get(k, 0.0))
            else:
                for k in phys_keys:
                    phys_features_cache[k].append(defaults.get(k, 0.0))

    for j, f_name in enumerate(feature_names):
        # Handle z-scored feature naming convention
        base_name = f_name[:-2] if f_name.endswith("_z") else f_name

        if base_name in candidates_df.columns:
            vals = candidates_df[base_name].fill_null(defaults.get(base_name, 0.0)).to_numpy()
            X[:, j] = vals.astype(np.float32)
        elif base_name in CANDIDATE_ALIASES and any(a in candidates_df.columns for a in CANDIDATE_ALIASES[base_name]):
            matched_alias = next(a for a in CANDIDATE_ALIASES[base_name] if a in candidates_df.columns)
            vals = candidates_df[matched_alias].fill_null(defaults.get(base_name, 0.0)).to_numpy()
            X[:, j] = vals.astype(np.float32)
        elif base_name == "popularity" and "log_substances" in candidates_df.columns and "log_pubmed" in candidates_df.columns:
            pop = (candidates_df["log_substances"].fill_null(0.0) + candidates_df["log_pubmed"].fill_null(0.0)).to_numpy()
            X[:, j] = pop.astype(np.float32)
        elif base_name in ("frag_score", "physics_score") and frag_scores is not None:
            X[:, j] = frag_scores
        elif base_name in ("frag_score_norm", "physics_score_norm") and frag_scores is not None:
            X[:, j] = min_max_normalize(frag_scores)
        elif base_name == "neural_score" and neural_scores is not None:
            X[:, j] = neural_scores
        elif base_name == "neural_score_norm" and neural_scores is not None:
            X[:, j] = min_max_normalize(neural_scores)
        elif base_name in phys_features_cache:
            X[:, j] = np.array(phys_features_cache[base_name], dtype=np.float32)
        elif base_name == "mass_delta" and smiles_col and ("query_neutral_mass" in query_meta or "precursor_neutral_mass" in query_meta):
            q_mass = float(query_meta.get("query_neutral_mass", query_meta.get("precursor_neutral_mass", 0.0)))
            if "mw" in phys_features_cache:
                X[:, j] = np.array([q_mass - mw for mw in phys_features_cache["mw"]], dtype=np.float32)
            else:
                X[:, j] = defaults.get("mass_delta", 0.0)
        else:
            X[:, j] = defaults.get(base_name, 0.0)

        # Apply z-scoring if requested by feature suffix
        if f_name.endswith("_z"):
            std = float(np.std(X[:, j]))
            mean = float(np.mean(X[:, j]))
            if std > 1e-6:
                X[:, j] = (X[:, j] - mean) / (std + 1e-6)
            else:
                X[:, j] = 0.0

    # Ensure no NaN or Inf in feature matrix
    X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)
    return X


class Class3Ranker:
    """Class 3 Model Wrapper for Candidate Scoring and Ranking."""

    def __init__(
        self,
        model_or_dir: Union[str, Path, Any] = DEFAULT_ARTIFACT_DIR,
        feature_names: Optional[List[str]] = None,
        feature_defaults: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        use_zscores: Optional[bool] = None,
    ):
        self.artifact_dir: Optional[Path] = None
        if isinstance(model_or_dir, (str, Path)):
            artifact_dir = Path(model_or_dir)
            self.artifact_dir = artifact_dir
            model_path = artifact_dir / "model.joblib"
            pt_path = artifact_dir / "model.pt"
            feat_path = artifact_dir / "feature_names.json"
            meta_path = artifact_dir / "metadata.json"

            if model_path.is_file():
                self.model = joblib.load(model_path)
            elif pt_path.is_file():
                import torch
                self.model = torch.load(pt_path, map_location="cpu")
            else:
                raise FileNotFoundError(f"Model artifact not found at {artifact_dir}")

            if feat_path.is_file():
                self.feature_names = json.loads(feat_path.read_text())
            else:
                self.feature_names = feature_names or DEFAULT_FEATURE_NAMES

            if meta_path.is_file():
                self.metadata = json.loads(meta_path.read_text())
            else:
                self.metadata = metadata or {}

            self.feature_defaults = self.metadata.get("feature_defaults", feature_defaults or DEFAULT_FEATURE_DEFAULTS)
            self.use_zscores = self.metadata.get("use_zscores", use_zscores if use_zscores is not None else False)
        else:
            # Direct model instance provided
            self.model = model_or_dir
            self.feature_names = feature_names or DEFAULT_FEATURE_NAMES
            self.metadata = metadata or {}
            self.feature_defaults = feature_defaults or DEFAULT_FEATURE_DEFAULTS
            self.use_zscores = use_zscores if use_zscores is not None else False

    def score(
        self,
        query_meta: Dict[str, Any],
        query_spectrum: Dict[str, Any],
        candidates_df: Union[pl.DataFrame, Sequence[Dict[str, Any]], Any],
    ) -> np.ndarray:
        """Compute 1D float32 scores for candidates adhering strictly to Interface Contract."""
        cand_df = normalize_candidates_table(candidates_df)
        n = len(cand_df)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        X = extract_candidate_features(
            query_meta=query_meta,
            query_spectrum=query_spectrum,
            candidates_df=cand_df,
            feature_names=self.feature_names,
            feature_defaults=self.feature_defaults,
            compute_physics=True,
            compute_neural=False,
        )

        # Apply within-query z-scoring if configured
        if self.use_zscores and n > 1:
            std = np.std(X, axis=0, keepdims=True)
            mean = np.mean(X, axis=0, keepdims=True)
            X = np.where(std > 1e-6, (X - mean) / (std + 1e-6), 0.0)

        # Model evaluation polymorphism
        if hasattr(self.model, "predict_proba"):
            scores = self.model.predict_proba(X)
            if scores.ndim == 2:
                scores_arr = scores[:, 1]
            else:
                scores_arr = scores
        elif hasattr(self.model, "predict"):
            scores = self.model.predict(X)
            scores_arr = scores
        elif hasattr(self.model, "forward"):
            import torch
            with torch.no_grad():
                t = torch.tensor(X, dtype=torch.float32)
                scores_arr = self.model(t).cpu().numpy().squeeze()
        elif isinstance(self.model, dict) and "weights" in self.model:
            w = np.array([self.model["weights"].get(f, 0.0) for f in self.feature_names], dtype=np.float32)
            scores_arr = X @ w
        else:
            scores_arr = np.zeros(n, dtype=np.float32)

        scores_arr = np.asarray(scores_arr, dtype=np.float32).reshape(-1)
        # Guarantee no NaN / Inf in returned scores
        return np.nan_to_num(scores_arr, nan=-999.0, posinf=999.0, neginf=-999.0)

    # Alias conforming to class method interface
    score_candidates = score

    def rank(
        self,
        query_meta: Dict[str, Any],
        query_spectrum: Dict[str, Any],
        candidates_df: Union[pl.DataFrame, Sequence[Dict[str, Any]], Any],
        top_k: int = 25,
    ) -> List[str]:
        """Rank candidates and return top <= 25 candidate identifiers (SMILES or keys)."""
        cand_df = normalize_candidates_table(candidates_df)
        n = len(cand_df)
        if n == 0:
            return []

        scores = self.score(query_meta, query_spectrum, cand_df)
        order = np.argsort(-scores)

        # Identify candidate identifier column
        smiles_col = next((c for c in CANDIDATE_ALIASES["candidate_smiles"] if c in cand_df.columns), None)
        key_col = next((c for c in CANDIDATE_ALIASES["candidate_key"] if c in cand_df.columns), None)

        if smiles_col:
            identifiers = cand_df[smiles_col].to_list()
        elif key_col:
            identifiers = [str(k) for k in cand_df[key_col].to_list()]
        else:
            identifiers = [str(i) for i in range(n)]

        seen = set()
        ranked = []
        for idx in order:
            val = identifiers[idx]
            if val and val not in seen:
                seen.add(val)
                ranked.append(val)
            if len(ranked) >= top_k:
                break
        return ranked

    # Alias conforming to class method interface
    rank_candidates = rank

    def save_model(self, artifact_dir: Union[str, Path]) -> None:
        """Save model and metadata to artifact directory."""
        out_path = Path(artifact_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out_path / "model.joblib")
        (out_path / "feature_names.json").write_text(json.dumps(self.feature_names, indent=2))
        meta = dict(self.metadata)
        meta["feature_defaults"] = self.feature_defaults
        meta["use_zscores"] = self.use_zscores
        (out_path / "metadata.json").write_text(json.dumps(meta, indent=2))

    save = save_model

    @classmethod
    def load_model(cls, artifact_dir: Union[str, Path]) -> Class3Ranker:
        """Load trained ranker from artifact directory."""
        return cls(model_or_dir=artifact_dir)

    load = load_model


# Global cached ranker instance for zero-overhead inference
_GLOBAL_RANKER: Optional[Class3Ranker] = None


def get_default_ranker() -> Class3Ranker:
    """Retrieve or lazily initialize global Class3Ranker."""
    global _GLOBAL_RANKER
    if _GLOBAL_RANKER is None:
        _GLOBAL_RANKER = Class3Ranker(DEFAULT_ARTIFACT_DIR)
    return _GLOBAL_RANKER


def score_candidates(
    query_meta: dict,
    query_spectrum: dict,
    candidates_df: Union[pl.DataFrame, Sequence[Dict[str, Any]], Any],
    ranker: Optional[Class3Ranker] = None,
) -> np.ndarray:
    """Score candidates adhering strictly to PROJECT.md § Interface Contracts.
    
    Args:
        query_meta: Dict with query metadata (e.g. {'molecule_id': ..., 'precursor_neutral_mass': ...})
        query_spectrum: Dict with spectrum data ({'mz': np.ndarray, 'it': np.ndarray, 'prec': float, 'mode': int, 'adduct': str})
        candidates_df: pl.DataFrame or list[dict] with candidate structures/features
        ranker: Optional pre-loaded Class3Ranker instance (defaults to loaded artifact)
        
    Returns:
        1D np.ndarray of float32 scores corresponding to each candidate.
    """
    active_ranker = ranker if ranker is not None else get_default_ranker()
    return active_ranker.score(query_meta, query_spectrum, candidates_df)


def rank_candidates(
    query_meta: dict,
    query_spectrum: dict,
    candidates_df: Union[pl.DataFrame, Sequence[Dict[str, Any]], Any],
    top_k: int = 25,
    ranker: Optional[Class3Ranker] = None,
) -> List[str]:
    """Score candidates and return top <= 25 candidate identifiers."""
    active_ranker = ranker if ranker is not None else get_default_ranker()
    return active_ranker.rank(query_meta, query_spectrum, candidates_df, top_k=top_k)
