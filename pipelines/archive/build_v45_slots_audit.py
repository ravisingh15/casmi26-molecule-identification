"""Build v45 = v41 + always-aggressive PubChem slots + hidden-run merge audit.

The only behavioral change in the frozen pipeline is:

    SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
 -> SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [2, 4, 6, 8, 10]

Everything else (neural 0.25 fusion, promotion thresholds, candidate generation,
Engine-2 placement) is byte-for-byte the v41 recipe.  A new final frozen cell
writes merge_audit.csv comparing the v41 slot policy with the v45 slot policy
per hidden-test molecule.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "notebooks/casmi26-v41-neural025-reproduction"
SRC_NB = SRC_DIR / "casmi26-v41-neural025-reproduction.ipynb"
OUT_DIR = ROOT / "notebooks/archive/versions/casmi26-v45-aggressive-slots-audit"
OUT_NB = OUT_DIR / "casmi26-v45-aggressive-slots-audit.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v45-aggressive-slots-audit"
KERNEL_TITLE = "casmi26-v45-aggressive-slots-audit"

OLD_SLOT_LINE = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]"
NEW_SLOT_LINE = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [2, 4, 6, 8, 10]"

AUDIT_CELL = '''"""v45 hidden-run merge audit: v41 gentle slots vs v45 always-aggressive slots.

This cell runs after the original submission is written and does not change it.
For every hidden-test molecule it reconstructs the v41 merge with the original
gentle slot list, compares that list with the actual v45 list, and records the
gate/promotion evidence needed to explain any score movement.
"""
V41_GENTLE = [4, 8, 12, 16, 20]
_prom = {r["molecule_id"]: r for r in promotion_audit}
_final45 = {mid: s.split(";") for mid, s in rows}
_audit_rows = []
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    final45 = _final45.get(mid, [])
    base25 = list(smis[:25])
    base_set = set(smis)
    pc_set = set(p["pc"]) - base_set if p is not None and p.get("pc") else set()
    if p is None or not p["pc"]:
        branch = "no_pc"
        rel = channel_S = channel_pop = None
        n_pc = 0
        final41 = base25
        promoted = False
    elif lib_max >= LIB_TAU:
        branch = "untouched"
        rel = channel_S = channel_pop = None
        n_pc = len(p["pc"])
        final41 = base25
        promoted = False
    else:
        rel = ((p["fz_top"] if p.get("fz_top") is not None else p["pc_fz"][0])
               - p["best_pool_fz"]) if np.isfinite(p["best_pool_fz"]) else 1e9
        branch = "aggressive" if rel > REL_TH else "gentle"
        channel_S = p.get("S")
        channel_pop = float(p.get("top_pop") or 0.0)
        n_pc = len(p["pc"])
        pr = _prom.get(mid, {})
        promoted = bool(pr.get("new_promote", False))
        slots41 = SLOTS_AGG if rel > REL_TH else V41_GENTLE
        if promoted:
            final41 = promote(smis, keys, p["pc"], p["pc_keys"], slots41)
        else:
            final41 = merge(smis, keys, p["pc"], p["pc_keys"], slots41)
    pr = _prom.get(mid, {})
    _audit_rows.append(dict(
        molecule_id=mid,
        lib_max=float(lib_max),
        n_pc=n_pc,
        n_base=len(smis),
        branch_v41=branch,
        rel=rel,
        channel_S=channel_S,
        channel_pop=channel_pop,
        candidate_S=pr.get("candidate_S"),
        candidate_pop=pr.get("candidate_pop"),
        candidate_rel=pr.get("candidate_rel"),
        promoted=promoted,
        promotion_changed=bool(pr.get("changed", False)),
        slots_v45="aggressive" if branch in ("aggressive", "gentle") else "none",
        changed_by_v45=bool(branch == "gentle"),
        set_changed=bool(set(final41) != set(final45)),
        order_changed=bool(final41 != final45),
        top1_changed=bool((final41[:1] or [""]) != (final45[:1] or [""])),
        n_base_v41=sum(1 for s in final41 if s in base_set),
        n_pc_v41=sum(1 for s in final41 if s in pc_set),
        n_base_v45=sum(1 for s in final45 if s in base_set),
        n_pc_v45=sum(1 for s in final45 if s in pc_set),
        n_final=len(final45),
    ))
_audit = pd.DataFrame(_audit_rows)
_audit.to_csv("merge_audit.csv", index=False)
print("MERGE AUDIT rows", len(_audit),
      "| v45-treatment", int(_audit.changed_by_v45.sum()),
      "| order_changed", int(_audit.order_changed.sum()),
      "| top1_changed", int(_audit.top1_changed.sum()),
      "| set_changed", int(_audit.set_changed.sum()))
print("MERGE AUDIT by branch", _audit.groupby("branch_v41").size().to_dict())
print("MERGE AUDIT by lib_max<0.9",
      _audit.assign(novel=_audit.lib_max < LIB_TAU).groupby("novel").size().to_dict())
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    assert count == 1, f"{label}: expected one occurrence, found {count}"
    return text.replace(old, new, 1)


def main() -> None:
    src_nb_bytes = SRC_NB.read_bytes()
    src_nb = json.loads(src_nb_bytes)
    wrapper = src_nb["cells"][4]["source"]
    assert isinstance(wrapper, str), "v41 wrapper cell 4 must be a string"
    old_sha = re.search(r"FROZEN_SHA256='([0-9a-f]{64})'", wrapper).group(1)
    old_b64 = re.search(r"FROZEN_B64='([^']+)'", wrapper).group(1)
    frozen_bytes = base64.b64decode(old_b64)
    assert sha(frozen_bytes) == old_sha, "v41 frozen hash does not match its B64"
    frozen = json.loads(frozen_bytes)

    # 1. Patch the one behavioral line in frozen cell 26.
    cell26 = frozen["cells"][26]
    source26 = "".join(cell26["source"])
    assert source26.count(OLD_SLOT_LINE) == 1, "unexpected v41 slot line"
    source26 = source26.replace(OLD_SLOT_LINE, NEW_SLOT_LINE, 1)
    cell26["source"] = source26.splitlines(keepends=True)
    assert "".join(cell26["source"]).count(NEW_SLOT_LINE) == 1

    # 2. Append the audit as the final frozen code cell.  The runner executes all
    #    code cells in order; the original submission has already been written.
    assert any(c["cell_type"] == "code" for c in frozen["cells"])
    audit_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "v45mergeaudit",
        "metadata": {},
        "outputs": [],
        "source": AUDIT_CELL.splitlines(keepends=True),
    }
    frozen["cells"].append(audit_cell)

    new_frozen_bytes = json.dumps(
        frozen, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    new_sha = sha(new_frozen_bytes)
    new_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    # 3. Replace the embedded frozen notebook and its pinned hash in the wrapper.
    new_wrapper = replace_once(
        wrapper, f"FROZEN_SHA256='{old_sha}'", f"FROZEN_SHA256='{new_sha}'",
        "FROZEN_SHA256",
    )
    new_wrapper = replace_once(
        new_wrapper, f"FROZEN_B64='{old_b64}'", f"FROZEN_B64='{new_b64}'",
        "FROZEN_B64",
    )
    src_nb["cells"][4]["source"] = new_wrapper

    # 4. Refresh user-facing provenance.  The executable cells 2/6/8/10 are
    #    unchanged except for the FileLink list that exposes the audit file.
    src_nb["cells"][0]["source"] = (
        "# v45: v41 + always-aggressive PubChem slots + merge audit\n"
        "A/B experiment against the verified v41 public score **0.466**. The only "
        "behavioral change is that the PubChem merge uses the aggressive slot list "
        "`[2, 4, 6, 8, 10]` for every eligible molecule instead of choosing between "
        "`[2, 4, 6, 8, 10]` and `[4, 8, 12, 16, 20]` by channel margin. Neural "
        "weight 0.25, promotion thresholds, candidate generation and Engine-2 "
        "placement are unchanged. The run writes `merge_audit.csv`, which compares "
        "the v41 and v45 merge outcomes per hidden-test molecule. No score is "
        "claimed before the submission is measured.\n"
    )
    src_nb["cells"][1]["source"] = replace_once(
        src_nb["cells"][1]["source"],
        "# CASMI26 — Corrected PubChem + fixed neural 0.15",
        "# CASMI26 — v45 aggressive PubChem slots + merge audit (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = src_nb["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    src_nb["cells"][10]["source"] = replace_once(
        cell10_source,
        "'neural_rerank_audit.csv','pubchem_promotion_audit.csv','execution_receipt.json']",
        "'neural_rerank_audit.csv','pubchem_promotion_audit.csv','merge_audit.csv',"
        "'execution_receipt.json']",
        "cell 10 FileLink list",
    )

    # 5. Write the derived notebook and metadata.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(src_nb, ensure_ascii=False, indent=1) + "\n")

    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text())
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    # 6. Self-checks on the artifact we will push.
    written = json.loads(OUT_NB.read_text())
    written_wrapper = written["cells"][4]["source"]
    assert f"FROZEN_SHA256='{new_sha}'" in written_wrapper
    assert f"FROZEN_B64='{new_b64}'" in written_wrapper
    decoded = base64.b64decode(re.search(r"FROZEN_B64='([^']+)'", written_wrapper).group(1))
    assert sha(decoded) == new_sha
    decoded_nb = json.loads(decoded)
    assert "".join(decoded_nb["cells"][26]["source"]).count(NEW_SLOT_LINE) == 1
    assert decoded_nb["cells"][-1]["id"] == "v45mergeaudit"
    assert "".join(decoded_nb["cells"][2]["source"]) == "".join(frozen["cells"][2]["source"])

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha(src_nb_bytes),
        "frozen_source_sha256_before": old_sha,
        "frozen_source_sha256_after": new_sha,
        "changes": [
            "frozen cell 26: SLOTS_GENTLE [4,8,12,16,20] -> [2,4,6,8,10]",
            "frozen cell 59: merge_audit.csv instrumentation (no behavior change)",
            "wrapper cell 4: re-encoded FROZEN_B64 and updated FROZEN_SHA256",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "experiment": "always-aggressive PubChem slots vs v41 margin-gated slots",
        "control": "v41 public LB 0.466",
        "expected_panel_effect": {
            "pubchem_present": 0.041,
            "truly_novel": -0.006,
            "library_present": -0.002,
            "net": "<= +0.01 unless the hidden test is heavily PubChem-present",
        },
        "notebook_sha256": sha(OUT_NB.read_bytes()),
        "kernel": KERNEL_ID,
        "competition_submission": True,
        "measured_public_score": None,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"old frozen sha: {old_sha}")
    print(f"new frozen sha: {new_sha}")
    print(f"frozen bytes: {len(frozen_bytes)} -> {len(new_frozen_bytes)}")
    print(f"notebook: {OUT_NB}")
    print(f"notebook sha: {manifest['notebook_sha256']}")
    print(f"kernel: {KERNEL_ID}")


if __name__ == "__main__":
    main()
