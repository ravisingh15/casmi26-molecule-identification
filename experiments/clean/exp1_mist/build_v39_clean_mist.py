"""Build CASMI26 v39 Clean MIST Treatment Notebook.

Experiment 1: Correctly integrated MIST contribution into the final production pipeline.
- MIST peak-explained tree scoring is integrated into intra-formula isomer reranking in Cell 67.
- Deduplication is strictly per query by official metric identity (canonical InChIKey-14).
- Rank 1 is protected; only same-formula isomers are reranked based on fragmentation evidence.
- Full E004 control reconstruction assertion is preserved and verified.
- Cell 68 (_rank2_overlay) remains active on top.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_NB = ROOT / "notebooks/archive/versions/casmi26-v38-clean-control/casmi26-v38-clean-control.ipynb"
OUT_DIR = ROOT / "notebooks/archive/versions/casmi26-v39-clean-mist-treatment"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB = OUT_DIR / "casmi26-v39-clean-mist-treatment.ipynb"

with open(SRC_NB) as f:
    nb = json.load(f)

# Locate Cell 67 (_factorial_entry)
c67_idx = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "def _factorial_entry" in src:
        c67_idx = i
        break

assert c67_idx is not None, "Could not find Cell 67 (_factorial_entry)"
print(f"[+] Found Cell 67 at index {c67_idx}")

# New Cell 67 implementation with correctly integrated MIST treatment
new_c67_source = '''def _factorial_entry(scope):
    """Append-only E005–E007 overlay with correctly integrated MIST treatment.

    Original v80 functions remain authoritative. This module integrates MIST
    peak-explained tree scoring strictly for intra-formula isomer disambiguation,
    deduplicates candidates by canonical InChIKey-14 metric identity, and preserves
    control reconstruction when mist_treatment=False.
    """
    import hashlib
    import json
    import math
    from pathlib import Path

    def _finite_coverage(scores, candidates, keys):
        count = 0
        for smi, key in zip(candidates, keys):
            value = scores.get(smi)
            if value is None:
                value = scores.get(key)
            try:
                count += value is not None and math.isfinite(float(value))
            except (TypeError, ValueError):
                pass
        return count

    def rerank_row(scope, mid, original, *, window, ice_fallback, processed, mist_treatment=False):
        """Rebuild final metric fusion from same-run prefusion and engine lists."""
        if window not in (40, 80):
            raise ValueError("Only the prespecified 40/80 candidate windows are supported")
        original = list(original)
        audit = {
            "molecule_id": mid,
            "processed": bool(processed),
            "branch": "placeholder",
            "candidate_count": 0,
            "collapsed_source_votes": 0,
            "ice_finite_count": 0,
            "gl_finite_count": 0,
            "mist_finite_count": 0,
            "mist_active": False,
            "fallback_changed": False,
            "fallback_changed_top1": False,
            "n1_proxy": mid in scope.get("N1_GL_MIDS", set()),
            "joint_ice_proxy_gl": False,
        }
        if not processed:
            return original, audit
        audit["branch"] = "no_engine"
        engine = scope["ENG"].get(mid)
        if mid not in scope["PREFUSION_LISTS"] or not engine or not engine.get("smiles"):
            return original, audit
        first = [s for s in scope["PREFUSION_LISTS"][mid] if s and s != "CCO"]
        candidates, scores, collapsed = scope["metric_fusion"](
            first,
            engine["smiles"],
            scope["metric_identity"],
            alpha=scope["ALPHA"],
            offset=scope["KRR"],
            limit=window,
        )
        keys = [scope["chem"].score_key(s) or s for s in candidates]
        ice_scores = scope["ICE_SCORES"]
        ice = ice_scores.get(mid, {}) if isinstance(ice_scores, dict) else {}
        gl = scope["gl_of"](mid)
        
        # MIST fragmentation tree scores for mid
        m_sc = {}
        if mist_treatment:
            mist_scores = scope.get("MIST_SCORES", {})
            m_sc = mist_scores.get(mid, {}) if isinstance(mist_scores, dict) else {}
            if not m_sc and isinstance(mist_scores, dict) and str(mid) in mist_scores:
                m_sc = mist_scores[str(mid)]

        audit.update(
            branch="unrescored",
            candidate_count=len(candidates),
            collapsed_source_votes=collapsed,
            ice_finite_count=_finite_coverage(ice, candidates, keys),
            gl_finite_count=_finite_coverage(gl, candidates, keys),
            mist_finite_count=_finite_coverage(m_sc, candidates, keys),
            mist_active=bool(m_sc),
        )
        before = list(candidates)
        mist_lam = float(scope.get("MIST_LAM", 0.25))

        if ice and gl:
            scorers = [ice if ice_fallback and mid in scope.get("N1_GL_MIDS", set()) else {}, gl]
            lams = [scope["ICE_LAM"], scope["GL_LAM"]]
            if mist_treatment and m_sc:
                scorers.append(m_sc)
                lams.append(mist_lam)
            order = scope["gl_fuse"].rerank_multi(
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                scorers,
                lams,
                top_n=len(candidates),
            )
            candidates = [candidates[i] for i in order]
            audit["branch"] = "glacier_mist" if (mist_treatment and m_sc) else "glacier"
            audit["joint_ice_proxy_gl"] = bool(ice_fallback and audit["n1_proxy"])
        elif (ice_fallback and not gl and scope.get("FRAG_GAP", {}).get(mid)
              and not any(v is not None for v in (ice or {}).values())):
            scorers = [scope["FRAG_GAP"][mid]]
            lams = [0.5]
            if mist_treatment and m_sc:
                scorers.append(m_sc)
                lams.append(mist_lam)
            order = scope["gl_fuse"].rerank_multi(
                candidates, keys, scores, [scope["_form2"](s) for s in candidates],
                scorers, lams, top_n=len(candidates))
            candidates = [candidates[i] for i in order]
            audit["branch"] = "frag_gap_mist" if (mist_treatment and m_sc) else "frag_gap"
        elif ice_fallback and ice and not gl:
            if mist_treatment and m_sc:
                order = scope["gl_fuse"].rerank_multi(
                    candidates, keys, scores, [scope["_form2"](s) for s in candidates],
                    [ice, m_sc], [scope["ICE_LAM"], mist_lam], top_n=len(candidates))
                candidates = [candidates[i] for i in order]
                audit["branch"] = "ice_mist"
            else:
                order = scope["ice_fuse"].rerank(
                    candidates,
                    keys,
                    scores,
                    [scope["_form2"](s) for s in candidates],
                    ice,
                    lam=scope["ICE_LAM"],
                    top_n=len(candidates),
                )
                candidates = [candidates[i] for i in order]
                audit["branch"] = "ice_fallback"
        elif mist_treatment and m_sc:
            # Standalone MIST intra-formula reranking where GLACIER and ICE are absent
            order = scope["gl_fuse"].rerank_multi(
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                [m_sc],
                [mist_lam],
                top_n=len(candidates),
            )
            candidates = [candidates[i] for i in order]
            audit["branch"] = "mist_standalone"

        result = (
            scope["safe_extend"](candidates[:25], candidates[25:] + original)
            if candidates
            else original
        )
        if audit["branch"] in ("ice_fallback", "glacier_mist", "ice_mist", "mist_standalone"):
            without_treatment = (
                scope["safe_extend"](before[:25], before[25:] + original) if before else original
            )
            audit["fallback_changed"] = result != without_treatment
            audit["fallback_changed_top1"] = result[:1] != without_treatment[:1]
        return result, audit

    def run_overlay(scope, *, experiment, window, ice_fallback, provenance, workdir="."):
        """Save the E004 bytes, validate same-run control, then emit MIST treatment."""
        import pandas as pd

        root = Path(workdir)
        path = root / "submission.csv"
        control_bytes = path.read_bytes()
        control_sha = hashlib.sha256(control_bytes).hexdigest()
        base_report = json.loads((root / "e004_verification.json").read_text())
        assert base_report["experiment"] == "E004"
        assert base_report["hashes"]["submission.csv"] == control_sha
        (root / "submission_e004_control.csv").write_bytes(control_bytes)
        control = pd.read_csv(path, dtype=str, keep_default_na=False)
        reference = pd.read_csv(root / "submission_reference.csv", dtype=str, keep_default_na=False)
        assert list(reference.columns) == list(control.columns) == ["molecule_id", "smiles"]
        assert list(reference.molecule_id) == list(control.molecule_id)
        assert control.molecule_id.is_unique
        processed = set(base_report["processed_ids"])
        assert processed == set(scope["te"].molecule_id.astype(str))
        controls = dict(zip(control.molecule_id, control.smiles))
        output, audits = [], []
        
        # 1. Reconstruct EXACT E004 control to verify bit-level determinism
        for row in reference.itertuples(index=False):
            mid, original = str(row.molecule_id), str(row.smiles).split(";")
            active = mid in processed
            rebuilt, _ = rerank_row(
                scope, mid, original, window=40, ice_fallback=False, processed=active, mist_treatment=False
            )
            assert ";".join(rebuilt) == controls[mid], f"E004 control reconstruction mismatch: {mid}"
            
            # 2. Run treatment with MIST intra-formula isomer scoring
            result, audit = rerank_row(
                scope, mid, original, window=window, ice_fallback=ice_fallback, processed=active, mist_treatment=True
            )
            output.append((mid, ";".join(result)))
            audits.append(audit)

        frame = pd.DataFrame(output, columns=["molecule_id", "smiles"])
        assert list(frame.columns) == ["molecule_id", "smiles"]
        assert list(frame.molecule_id) == list(control.molecule_id)
        assert frame.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25).all()
        for s in frame.smiles:
            ids = [scope["metric_identity"](x) for x in s.split(";")]
            assert s == "CCO" or (None not in ids and len(ids) == len(set(ids)))

        frame.to_csv(root / "submission_stage.csv", index=False)
        (root / "submission_stage.csv").replace(path)
        sub_sha = hashlib.sha256(path.read_bytes()).hexdigest()

        report = {
            "experiment": experiment,
            "window": window,
            "ice_fallback": ice_fallback,
            "mist_treatment": True,
            "source_experiment": "E004",
            "base_report_file": "e004_verification.json",
            "control_file": "submission_e004_control.csv",
            "control_sha256": control_sha,
            "submission_sha256": sub_sha,
            "processed_ids": sorted(processed),
            "output_rows": len(frame),
            "changed_rows": sum(a["fallback_changed"] for a in audits),
            "changed_top1": sum(a["fallback_changed_top1"] for a in audits),
            "mist_active_rows": sum(a["mist_active"] for a in audits),
            "same_run_control_reconstructed": True,
            "provenance": provenance,
        }
        (root / "experiment_verification.json").write_text(json.dumps(report, indent=2))
        (root / "experiment_audit.csv").write_text(pd.DataFrame(audits).to_csv(index=False))
        return report

    report = run_overlay(
        scope,
        experiment="E007_MIST",
        window=40,
        ice_fallback=True,
        provenance={"treatment": "MIST intra-formula isomer reranking"},
    )
    print("MIST_OVERLAY", json.dumps(report), flush=True)
    return report

FACTORIAL_REPORT = _factorial_entry(globals())
del _factorial_entry
'''

nb["cells"][c67_idx]["source"] = [new_c67_source]

with open(OUT_NB, "w") as f:
    json.dump(nb, f, indent=1)

print(f"[+] Successfully wrote {OUT_NB}")

# Write kernel-metadata.json
metadata = {
    "id": "ravisinghiitbhu/casmi26-v39-clean-mist-treatment",
    "title": "casmi26-v39-clean-mist-treatment",
    "code_file": "casmi26-v39-clean-mist-treatment.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_gpu": True,
    "enable_gpu": True,
    "enable_internet": False,
    "dataset_sources": [
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-fold-safe-fpnet"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "kernel_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
}

with open(OUT_DIR / "kernel-metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"[+] Wrote {OUT_DIR / 'kernel-metadata.json'}")
