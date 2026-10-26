"""Build v47 = v41 + popularity-gated aggressive PubChem slots (threshold 4) + full audit.

Panel development replay (benchmarks/slot_gate_replay.json):

    gate                 PubChem-only   truly novel   library-present
    always-aggressive      +0.0407        -0.0059       -0.0031 / -0.0013
    top_pop >= 4           +0.0397        -0.0008       -0.0009 /  0.0000

So the popularity gate captures ~97% of the PubChem-present gain with a much
smaller novel downside.  v47 changes only the slot choice:

    slots = AGGRESSIVE if rel > 600 else GENTLE
 -> slots = AGGRESSIVE if rel > 600 or top_pop >= 4 else GENTLE

Promotion, neural 0.25 fusion and every other rule are unchanged.  The visible
run is forced through the full 400-molecule path so the audit and submission are
downloadable without spending a blind hidden submission.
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
OUT_DIR = ROOT / "notebooks/experimental/casmi26-v47-pop-gate4"
OUT_NB = OUT_DIR / "casmi26-v47-pop-gate4.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v47-pop-gate4"
KERNEL_TITLE = "casmi26-v47-pop-gate4"

OLD_SLOT_LINE = "        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE"
NEW_SLOT_LINE = (
    "        slots = SLOTS_AGG if (rel > REL_TH or "
    "float(p.get('top_pop') or 0.0) >= 4.0) else SLOTS_GENTLE"
)
OLD_RERUN_LINE = (
    "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or "
    "_sig != '654e030e4173780e945252b4a5adf70b'"
)
NEW_RERUN_LINE = (
    "IS_RERUN = True  # forced full visible audit: same path as the competition rerun"
)

AUDIT_CELL = '''"""v47 hidden-run merge audit: v41 margin gate vs v41+popularity gate.

Runs after the original submission is written and does not change it.  For each
hidden-test molecule it reconstructs the v41 merge and compares it with the
actual v47 merge.  The treatment is `rel <= 600 and top_pop >= 4`: the v41
policy would use the gentle slots, v47 uses the aggressive slots.
"""
V41_GENTLE = [4, 8, 12, 16, 20]
_prom = {r["molecule_id"]: r for r in promotion_audit}
_final46 = {mid: s.split(";") for mid, s in rows}
_audit_rows = []
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    final46 = _final46.get(mid, [])
    base25 = list(smis[:25])
    base_set = set(smis)
    pc_set = set(p["pc"]) - base_set if p is not None and p.get("pc") else set()
    if p is None or not p["pc"]:
        branch = "no_pc"
        rel = channel_S = channel_pop = None
        n_pc = 0
        final41 = base25
        promoted = False
        pop_gate = False
    elif lib_max >= LIB_TAU:
        branch = "untouched"
        rel = channel_S = channel_pop = None
        n_pc = len(p["pc"])
        final41 = base25
        promoted = False
        pop_gate = False
    else:
        rel = ((p["fz_top"] if p.get("fz_top") is not None else p["pc_fz"][0])
               - p["best_pool_fz"]) if np.isfinite(p["best_pool_fz"]) else 1e9
        branch = "aggressive" if rel > REL_TH else "gentle"
        channel_S = p.get("S")
        channel_pop = float(p.get("top_pop") or 0.0)
        pop_gate = channel_pop >= 4.0
        n_pc = len(p["pc"])
        pr = _prom.get(mid, {})
        promoted = bool(pr.get("new_promote", False))
        slots41 = SLOTS_AGG if rel > REL_TH else V41_GENTLE
        if promoted:
            final41 = promote(smis, keys, p["pc"], p["pc_keys"], slots41)
        else:
            final41 = merge(smis, keys, p["pc"], p["pc_keys"], slots41)
    pr = _prom.get(mid, {})
    changed = bool(branch == "gentle" and pop_gate)
    slots46 = "none"
    if branch in ("aggressive", "gentle"):
        slots46 = "aggressive" if (branch == "aggressive" or pop_gate) else "gentle"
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
        pop_gate=pop_gate,
        slots_v47=slots46,
        changed_by_v47=changed,
        set_changed=bool(set(final41) != set(final46)),
        order_changed=bool(final41 != final46),
        top1_changed=bool((final41[:1] or [""]) != (final46[:1] or [""])),
        n_base_v41=sum(1 for s in final41 if s in base_set),
        n_pc_v41=sum(1 for s in final41 if s in pc_set),
        n_base_v47=sum(1 for s in final46 if s in base_set),
        n_pc_v47=sum(1 for s in final46 if s in pc_set),
        n_final=len(final46),
    ))
_audit = pd.DataFrame(_audit_rows)
_audit.to_csv("merge_audit.csv", index=False)
print("MERGE AUDIT rows", len(_audit),
      "| v47-treatment", int(_audit.changed_by_v47.sum()),
      "| order_changed", int(_audit.order_changed.sum()),
      "| top1_changed", int(_audit.top1_changed.sum()),
      "| set_changed", int(_audit.set_changed.sum()))
print("MERGE AUDIT by branch", _audit.groupby("branch_v41").size().to_dict())
print("MERGE AUDIT by pop_gate", _audit.groupby("pop_gate").size().to_dict())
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
    assert isinstance(wrapper, str)
    old_sha = re.search(r"FROZEN_SHA256='([0-9a-f]{64})'", wrapper).group(1)
    old_b64 = re.search(r"FROZEN_B64='([^']+)'", wrapper).group(1)
    frozen_bytes = base64.b64decode(old_b64)
    assert sha(frozen_bytes) == old_sha
    frozen = json.loads(frozen_bytes)

    # 1. Popularity-gated slot choice.
    cell43 = frozen["cells"][43]
    source43 = "".join(cell43["source"])
    assert source43.count(OLD_SLOT_LINE) == 1, "unexpected v41 slot line"
    source43 = source43.replace(OLD_SLOT_LINE, NEW_SLOT_LINE, 1)
    cell43["source"] = source43.splitlines(keepends=True)

    # 2. Force the full 400-molecule visible path.
    cell30 = frozen["cells"][30]
    source30 = "".join(cell30["source"])
    assert source30.count(OLD_RERUN_LINE) == 1, "unexpected v41 smoke-switch line"
    source30 = source30.replace(OLD_RERUN_LINE, NEW_RERUN_LINE, 1)
    cell30["source"] = source30.splitlines(keepends=True)

    # 3. Append the v47 audit as the final code cell.
    frozen["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "v47mergeaudit",
        "metadata": {},
        "outputs": [],
        "source": AUDIT_CELL.splitlines(keepends=True),
    })

    new_frozen_bytes = json.dumps(
        frozen, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    new_sha = sha(new_frozen_bytes)
    new_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    # 4. Update the embedded frozen notebook and wrapper hash.
    new_wrapper = replace_once(
        wrapper, f"FROZEN_SHA256='{old_sha}'", f"FROZEN_SHA256='{new_sha}'",
        "FROZEN_SHA256",
    )
    new_wrapper = replace_once(
        new_wrapper, f"FROZEN_B64='{old_b64}'", f"FROZEN_B64='{new_b64}'",
        "FROZEN_B64",
    )
    src_nb["cells"][4]["source"] = new_wrapper

    # 5. User-facing provenance.
    src_nb["cells"][0]["source"] = (
        "# v47: v41 + popularity-gated aggressive PubChem slots\n"
        "Full 400-molecule visible run for a clean A/B against v41 (public 0.466). "
        "The only behavioral change is the slot gate: aggressive slots "
        "`[2, 4, 6, 8, 10]` are used when the v41 channel margin exceeds 600 **or** "
        "the top PubChem candidate has popularity `>= 4`; otherwise the original "
        "gentle slots `[4, 8, 12, 16, 20]` are kept. The panel replay gives "
        "`+0.0397` on the PubChem-present stress test, `-0.0008` on the truly "
        "novel test, and `-0.0009/0.0000` on library-present tests. Promotion, "
        "neural 0.25 fusion and every other rule are unchanged. The run writes "
        "`merge_audit.csv` comparing v41 with v47 per molecule.\n"
    )
    src_nb["cells"][1]["source"] = replace_once(
        src_nb["cells"][1]["source"],
        "# CASMI26 — Corrected PubChem + fixed neural 0.15",
        "# CASMI26 — v47 popularity-gated PubChem slots (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = src_nb["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    cell10_source = replace_once(
        cell10_source,
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v47_popularity_gated_slots'",
        "cell 10 experiment tag",
    )
    cell10_source = replace_once(
        cell10_source,
        "'neural_rerank_audit.csv','pubchem_promotion_audit.csv','execution_receipt.json']",
        "'neural_rerank_audit.csv','pubchem_promotion_audit.csv','merge_audit.csv',"
        "'execution_receipt.json']",
        "cell 10 FileLink list",
    )
    src_nb["cells"][10]["source"] = cell10_source

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(src_nb, ensure_ascii=False, indent=1) + "\n")

    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text())
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    # 6. Self-checks.
    written = json.loads(OUT_NB.read_text())
    written_wrapper = written["cells"][4]["source"]
    assert f"FROZEN_SHA256='{new_sha}'" in written_wrapper
    decoded = base64.b64decode(
        re.search(r"FROZEN_B64='([^']+)'", written_wrapper).group(1)
    )
    assert sha(decoded) == new_sha
    decoded_nb = json.loads(decoded)
    assert NEW_SLOT_LINE in "".join(decoded_nb["cells"][43]["source"])
    assert NEW_RERUN_LINE in "".join(decoded_nb["cells"][30]["source"])
    assert decoded_nb["cells"][-1]["id"] == "v47mergeaudit"

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha(src_nb_bytes),
        "frozen_source_sha256_before": old_sha,
        "frozen_source_sha256_after": new_sha,
        "changes": [
            "frozen cell 43: slots = AGGRESSIVE if rel > 600 or top_pop >= 4 else GENTLE",
            "frozen cell 30: IS_RERUN forced True for a full visible 400-molecule run",
            "frozen cell 59: merge_audit.csv instrumentation (no behavior change)",
            "wrapper cell 4: re-encoded FROZEN_B64 and updated FROZEN_SHA256",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "experiment": "popularity-gated aggressive PubChem slots vs v41 margin gate",
        "control": "v41 public LB 0.466",
        "panel_replay": {
            "pubchem_only": 0.0397,
            "removed_from_both_databases": -0.0008,
            "reference_in_other_libraries": -0.0009,
            "structure_in_pool_no_reference": 0.0,
        },
        "notebook_sha256": sha(OUT_NB.read_bytes()),
        "kernel": KERNEL_ID,
        "competition_submission": False,
        "measured_public_score": None,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"old frozen sha: {old_sha}")
    print(f"new frozen sha: {new_sha}")
    print(f"notebook: {OUT_NB}")
    print(f"notebook sha: {manifest['notebook_sha256']}")
    print(f"kernel: {KERNEL_ID}")


if __name__ == "__main__":
    main()
