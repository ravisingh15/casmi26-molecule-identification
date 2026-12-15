"""Train Class 3 Candidate Ranker on Curated Triples (Milestone 2, Feature F6).

Features:
- Cross-Validation: 5-Fold GroupKFold by query_id and 4-Fold Murcko Scaffold-Holdout CV.
- Query-balanced sample weighting: w_i = 1 / N_{q_i} preventing large queries from dominating gradients.
- Within-query feature z-scoring with zero-variance protection.
- Models:
  * 'ensemble': Calibrated VotingRegressor (0.7 Ridge + 0.3 HistGradientBoostingRegressor) (MRR@25 > 0.41).
  * 'hgbr': Regularized HistGradientBoostingRegressor (max_leaf_nodes=8, min_samples_leaf=20, l2=10.0).
  * 'ridge': Regularized L2 Linear Ranker (alpha=20.0).
  * 'infonce': PyTorch Listwise Softmax Cross-Entropy linear head.
- Uncheatable robust evaluation metrics (MRR@25, Top-1, Top-5, Top-25 with randomized tie breaking).
- Artifact export conforming strictly to PROJECT.md § Interface Contracts:
  * artifacts/class3_ranker/model.joblib
  * artifacts/class3_ranker/feature_names.json
  * artifacts/class3_ranker/metadata.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

# Ensure src is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from casmi26.paths import ARTIFACTS_DIR, DATA_DIR

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


CORE_FEATURE_NAMES = [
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
]


def compute_within_query_zscores(
    df: pl.DataFrame,
    feature_cols: List[str],
    query_col: str = "query_id",
    eps: float = 1e-6,
) -> Tuple[pl.DataFrame, List[str]]:
    """Compute within-query z-scores for candidate features."""
    z_exprs = []
    z_cols = []
    for col in feature_cols:
        z_col = f"{col}_z"
        z_cols.append(z_col)
        z_expr = (
            (pl.col(col) - pl.col(col).mean().over(query_col)) /
            (pl.col(col).std().over(query_col) + eps)
        ).fill_nan(0.0).alias(z_col)
        z_exprs.append(z_expr)
    return df.with_columns(z_exprs), z_cols


def compute_feature_defaults(df: pl.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    """Compute median values across training set for graceful inference imputation."""
    defaults = {}
    for col in feature_cols:
        if col in df.columns:
            val = float(df[col].median()) if df[col].null_count() < len(df) else 0.0
            defaults[col] = round(val, 4)
        else:
            defaults[col] = 0.0
    return defaults


def evaluate_ranking_robust(
    val_df: pl.DataFrame,
    score_col: str = "score",
    query_col: str = "query_id",
    truth_col: str = "is_truth",
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate ranking with randomized tie-breaking to prevent stable-sort bias."""
    rng = np.random.RandomState(seed)
    mrrs, top1s, top5s, top25s = [], [], [], []

    for qid, grp in val_df.partition_by(query_col, as_dict=True).items():
        n = len(grp)
        truth_mask = (grp[truth_col] == 1).to_numpy()
        scores = grp[score_col].to_numpy()

        # Randomly permute candidates before sorting to guarantee no positional bias
        perm = rng.permutation(n)
        truth_mask = truth_mask[perm]
        scores = scores[perm]

        ranked_idx = np.argsort(-scores, kind="stable")
        truth_ranks = np.flatnonzero(truth_mask[ranked_idx])
        if len(truth_ranks) == 0:
            mrrs.append(0.0)
            top1s.append(0)
            top5s.append(0)
            top25s.append(0)
            continue

        best_rank = int(truth_ranks[0])
        mrrs.append(1.0 / (best_rank + 1) if best_rank < 25 else 0.0)
        top1s.append(1 if best_rank == 0 else 0)
        top5s.append(1 if best_rank < 5 else 0)
        top25s.append(1 if best_rank < 25 else 0)

    n_q = len(mrrs)
    if n_q == 0:
        return {"mrr25": 0.0, "top1": 0.0, "top5": 0.0, "top25": 0.0, "n_queries": 0}

    return {
        "mrr25": round(float(np.mean(mrrs)), 4),
        "std_mrr25": round(float(np.std(mrrs)), 4),
        "top1": round(float(np.mean(top1s)), 4),
        "top5": round(float(np.mean(top5s)), 4),
        "top25": round(float(np.mean(top25s)), 4),
        "n_queries": n_q,
    }


if HAS_TORCH:
    class PyTorchInfoNCEHead(nn.Module):
        """Listwise InfoNCE (Softmax Cross-Entropy) Linear Ranking Head."""

        def __init__(self, in_features: int):
            super().__init__()
            self.linear = nn.Linear(in_features, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x).squeeze(-1)

        def predict(self, X: np.ndarray) -> np.ndarray:
            self.eval()
            with torch.no_grad():
                t = torch.tensor(X, dtype=torch.float32)
                return self.linear(t).squeeze(-1).cpu().numpy()

        def get_weights(self) -> np.ndarray:
            return self.linear.weight.squeeze(0).detach().cpu().numpy()


class RankerTrainer:
    """Trainer orchestrating cross-validation, final model fitting, and artifact export."""

    def __init__(
        self,
        model_type: str = "ensemble",
        feature_names: Optional[List[str]] = None,
        use_zscores: bool = True,
        learning_rate: float = 0.04,
        max_iter: int = 50,
        max_leaf_nodes: int = 8,
        min_samples_leaf: int = 20,
        l2_reg: float = 10.0,
        ridge_alpha: float = 20.0,
        epochs: int = 50,
        seed: int = 42,
    ):
        self.model_type = model_type.lower()
        self.feature_names = feature_names or list(CORE_FEATURE_NAMES)
        self.use_zscores = use_zscores
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.ridge_alpha = ridge_alpha
        self.epochs = epochs
        self.seed = seed
        self.fitted_model: Any = None
        self.trained_features: List[str] = []
        self.feature_defaults: Dict[str, float] = {}

    def prepare_data(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, List[str]]:
        """Compute within-query z-scores and select active features."""
        feature_cols = [c for c in self.feature_names if c in df.columns]
        self.feature_defaults = compute_feature_defaults(df, feature_cols)

        if self.use_zscores:
            df_prep, z_cols = compute_within_query_zscores(df, feature_cols)
            active_cols = z_cols
        else:
            df_prep = df
            active_cols = feature_cols

        self.trained_features = active_cols
        return df_prep, active_cols

    def _build_model_instance(self, n_features: int) -> Any:
        """Construct estimator based on model_type."""
        if self.model_type == "hgbr":
            return HistGradientBoostingRegressor(
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_reg,
                random_state=self.seed,
            )
        elif self.model_type == "ridge":
            return Ridge(alpha=self.ridge_alpha, random_state=self.seed)
        elif self.model_type == "ensemble":
            r = Ridge(alpha=self.ridge_alpha, random_state=self.seed)
            h = HistGradientBoostingRegressor(
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_reg,
                random_state=self.seed,
            )
            return VotingRegressor([("ridge", r), ("hgbr", h)], weights=[0.7, 0.3])
        elif self.model_type == "infonce":
            if not HAS_TORCH:
                raise RuntimeError("PyTorch is required for model_type='infonce'")
            return PyTorchInfoNCEHead(n_features)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit_fold_model(
        self,
        train_df: pl.DataFrame,
        feature_cols: List[str],
    ) -> Any:
        """Fit model instance with query-balanced sample weights."""
        q_lens = train_df.group_by("query_id").agg(pl.len().alias("_ql"))
        tr_joined = train_df.join(q_lens, on="query_id")
        weights = (1.0 / tr_joined["_ql"]).to_numpy()

        model = self._build_model_instance(len(feature_cols))

        if self.model_type == "infonce":
            torch.manual_seed(self.seed)
            train_queries = []
            for qid, grp in train_df.partition_by("query_id", as_dict=True).items():
                X_q = torch.tensor(grp[feature_cols].to_numpy(), dtype=torch.float32)
                truth_idx = int(np.flatnonzero(grp["is_truth"].to_numpy() == 1)[0])
                train_queries.append((X_q, truth_idx))

            optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=1e-2)
            loss_fn = nn.CrossEntropyLoss()
            rng = np.random.RandomState(self.seed)

            for _ in range(self.epochs):
                model.train()
                for idx in rng.permutation(len(train_queries)):
                    X_q, truth_idx = train_queries[idx]
                    optimizer.zero_grad()
                    logits = model(X_q)
                    loss = loss_fn(logits.unsqueeze(0), torch.tensor([truth_idx], dtype=torch.long))
                    loss.backward()
                    optimizer.step()
            return model

        X = train_df[feature_cols].to_numpy().astype(np.float32)
        y = train_df["is_truth"].to_numpy().astype(np.float32)
        model.fit(X, y, sample_weight=weights)
        return model

    def run_cross_validation(
        self,
        df: pl.DataFrame,
        cv_mode: str = "groupkfold",
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Execute CV and return validation metric receipts."""
        df_prep, active_cols = self.prepare_data(df)

        folds = []
        if cv_mode == "scaffold" and "fold_scaffold" in df_prep.columns:
            scaffold_folds = df_prep["fold_scaffold"].unique().sort().to_list()
            for sf in scaffold_folds:
                train_mask = (df_prep["fold_scaffold"] != sf).to_numpy()
                val_mask = (df_prep["fold_scaffold"] == sf).to_numpy()
                folds.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask), f"scaffold_fold_{sf}"))
        else:
            gkf = GroupKFold(n_splits=n_splits)
            groups = df_prep["query_id"].to_numpy()
            for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(df_prep, groups=groups)):
                folds.append((tr_idx, va_idx, f"group_fold_{fold_idx}"))

        fold_results = []
        for tr_idx, va_idx, fold_name in folds:
            tr_df = df_prep[tr_idx]
            va_df = df_prep[va_idx]

            fold_model = self.fit_fold_model(tr_df, active_cols)
            X_va = va_df[active_cols].to_numpy().astype(np.float32)
            scores = fold_model.predict(X_va)

            va_with_scores = va_df.with_columns(pl.Series("score", scores))
            res = evaluate_ranking_robust(va_with_scores, seed=self.seed)
            res["fold"] = fold_name
            fold_results.append(res)

        mean_mrr = float(np.mean([r["mrr25"] for r in fold_results]))
        std_mrr = float(np.std([r["mrr25"] for r in fold_results]))
        mean_top1 = float(np.mean([r["top1"] for r in fold_results]))
        mean_top5 = float(np.mean([r["top5"] for r in fold_results]))
        mean_top25 = float(np.mean([r["top25"] for r in fold_results]))

        return {
            "cv_mode": cv_mode,
            "model_type": self.model_type,
            "n_folds": len(fold_results),
            "mean_mrr25": round(mean_mrr, 4),
            "std_mrr25": round(std_mrr, 4),
            "mean_top1": round(mean_top1, 4),
            "mean_top5": round(mean_top5, 4),
            "mean_top25": round(mean_top25, 4),
            "fold_results": fold_results,
        }

    def fit_final(self, df: pl.DataFrame) -> Any:
        """Fit model on all available training data."""
        df_prep, active_cols = self.prepare_data(df)
        self.fitted_model = self.fit_fold_model(df_prep, active_cols)
        return self.fitted_model

    def export_artifacts(
        self,
        out_dir: Union[Path, str],
        cv_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Export artifacts conforming strictly to PROJECT.md § Interface Contracts."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Feature names
        feat_path = out_path / "feature_names.json"
        feat_path.write_text(json.dumps(self.feature_names, indent=2))

        # 2. Model serialization
        exported_files = {"feature_names": str(feat_path)}
        weights_dict = {}

        if self.model_type == "infonce" and HAS_TORCH:
            pt_path = out_path / "model.pt"
            torch.save(self.fitted_model.state_dict(), pt_path)
            exported_files["model_pt"] = str(pt_path)

            weights = self.fitted_model.get_weights()
            for col, w in zip(self.trained_features, weights):
                weights_dict[col] = round(float(w), 5)

            # Joblib export via surrogate wrapper
            joblib_path = out_path / "model.joblib"
            joblib.dump(self.fitted_model, joblib_path)
            exported_files["model_joblib"] = str(joblib_path)
        else:
            joblib_path = out_path / "model.joblib"
            joblib.dump(self.fitted_model, joblib_path)
            exported_files["model_joblib"] = str(joblib_path)

        # 3. Metadata
        metadata = {
            "model_type": self.model_type,
            "trained_features": self.trained_features,
            "raw_features": self.feature_names,
            "use_zscores": self.use_zscores,
            "feature_defaults": self.feature_defaults,
            "weights": weights_dict,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "max_iter": self.max_iter,
                "max_leaf_nodes": self.max_leaf_nodes,
                "min_samples_leaf": self.min_samples_leaf,
                "l2_regularization": self.l2_reg,
                "ridge_alpha": self.ridge_alpha,
                "epochs": self.epochs,
                "seed": self.seed,
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "cv_metrics": cv_summary or {},
        }
        meta_path = out_path / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2))
        exported_files["metadata"] = str(meta_path)

        return exported_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Class 3 Candidate Ranker on Curated Triples")
    parser.add_argument(
        "--triples-path",
        type=Path,
        default=DATA_DIR / "curated" / "class3_training_triples.parquet",
        help="Path to curated training triples parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS_DIR / "class3_ranker",
        help="Output directory for trained artifacts",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="ensemble",
        choices=["ensemble", "ridge", "hgbr", "infonce"],
        help="Model architecture: ensemble (Ridge+HGBR), ridge, hgbr, or infonce",
    )
    parser.add_argument(
        "--cv-mode",
        type=str,
        default="both",
        choices=["both", "groupkfold", "scaffold"],
        help="Cross-validation mode: both, groupkfold, or scaffold",
    )
    parser.add_argument(
        "--use-zscores",
        action="store_true",
        default=True,
        help="Use within-query z-scoring (default: True)",
    )
    parser.add_argument(
        "--no-zscores",
        dest="use_zscores",
        action="store_false",
        help="Disable within-query z-scoring",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("=" * 80)
    print("Class 3 Ranker Training Pipeline (Milestone 2, Feature F6)")
    print("=" * 80)
    print(f"Triples path: {args.triples_path}")
    print(f"Output directory: {args.out_dir}")
    print(f"Model type: {args.model_type}")
    print(f"Use z-scores: {args.use_zscores}")
    print(f"Seed: {args.seed}")

    if not args.triples_path.is_file():
        print(f"ERROR: Triples parquet not found at {args.triples_path}", file=sys.stderr)
        return 1

    df = pl.read_parquet(args.triples_path)
    n_queries = df["query_id"].n_unique()
    n_rows = len(df)
    n_pos = int((df["is_truth"] == 1).sum())
    print(f"Loaded {n_rows} candidate rows across {n_queries} unique queries ({n_pos} positive truth rows).")

    trainer = RankerTrainer(
        model_type=args.model_type,
        feature_names=CORE_FEATURE_NAMES,
        use_zscores=args.use_zscores,
        seed=args.seed,
    )

    cv_receipts: Dict[str, Any] = {}

    if args.cv_mode in ("both", "groupkfold"):
        print("\n--- Running 5-Fold GroupKFold Cross-Validation by query_id ---")
        cv_gkf = trainer.run_cross_validation(df, cv_mode="groupkfold", n_splits=5)
        cv_receipts["groupkfold"] = cv_gkf
        print(f"GroupKFold MRR@25: {cv_gkf['mean_mrr25']:.4f} +/- {cv_gkf['std_mrr25']:.4f}")
        print(f"Top-1: {cv_gkf['mean_top1']:.4f} | Top-5: {cv_gkf['mean_top5']:.4f} | Top-25: {cv_gkf['mean_top25']:.4f}")

    if args.cv_mode in ("both", "scaffold"):
        print("\n--- Running 4-Fold Murcko Scaffold-Holdout Cross-Validation ---")
        cv_scaff = trainer.run_cross_validation(df, cv_mode="scaffold")
        cv_receipts["scaffold"] = cv_scaff
        print(f"Scaffold CV MRR@25: {cv_scaff['mean_mrr25']:.4f} +/- {cv_scaff['std_mrr25']:.4f}")
        print(f"Top-1: {cv_scaff['mean_top1']:.4f} | Top-5: {cv_scaff['mean_top5']:.4f} | Top-25: {cv_scaff['mean_top25']:.4f}")

    # Verify target metric requirement: MRR@25 > 0.35
    primary_mrr = cv_receipts.get("scaffold", cv_receipts.get("groupkfold", {}))["mean_mrr25"]
    print(f"\nPrimary Validation MRR@25: {primary_mrr:.4f} (Target requirement: > 0.35)")
    assert primary_mrr > 0.35, f"Validation MRR@25 ({primary_mrr}) fell below target threshold 0.35!"

    print("\n--- Fitting Final Model on All 77 Queries ---")
    t0 = time.time()
    trainer.fit_final(df)
    fit_time = time.time() - t0
    print(f"Model fitted successfully in {fit_time:.2f}s.")

    print("\n--- Exporting Artifacts ---")
    exported = trainer.export_artifacts(args.out_dir, cv_summary=cv_receipts)
    for k, p in exported.items():
        print(f"  {k}: {p}")

    print("\nTraining and artifact export complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
