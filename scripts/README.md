# Scripts

Operational helpers for the active workspace.

| Script | Purpose |
|---|---|
| [`kaggle_workflow.py`](kaggle_workflow.py) | Consolidated `push`, `status`, `output`, `submit` and `watch` commands for the active kernel. |
| [`dedupe_artifacts.py`](dedupe_artifacts.py) | Report duplicate large files and optionally replace them with hard links. |
| [`analyze_merge_audit.py`](analyze_merge_audit.py) | Summarise and compare v45b/v46 full-run merge audits. |
| `archive/` | Historical one-off watch/submit dispatch scripts, kept for provenance. |

## Kaggle workflow

```bash
# upload notebooks/casmi26-v46-submit
python scripts/kaggle_workflow.py push

# current status
python scripts/kaggle_workflow.py status

# wait, download to artifacts/kaggle/<slug>, then submit
python scripts/kaggle_workflow.py watch --download --submit

# drive another kernel
python scripts/kaggle_workflow.py status --kernel ravisinghiitbhu/casmi26-v47-pop-gate4
```

`watch` polls every 60 seconds by default and stops on `COMPLETE`, `ERROR` or `CANCEL`. Use `--timeout` and
`--interval` to change the loop, and `--no-download` to only wait.

## Deduplication

```bash
python scripts/dedupe_artifacts.py                 # report only
python scripts/dedupe_artifacts.py --apply         # hard-link exact duplicates
python scripts/dedupe_artifacts.py --root audits   # limit the scan
```

The default scan covers `archive/`, `audits/`, `experiments/` and `artifacts/` for files above the size
threshold. It never deletes content: duplicates become additional hard links, so every path remains valid.

## Merge audits

```bash
python scripts/analyze_merge_audit.py audits/2026-10-26-v45b
python scripts/analyze_merge_audit.py audits/2026-10-26-v45b audits/2026-10-26-v46
```

The audit CSVs are produced by the appended frozen cell in the full-run notebooks (`v45b`, `v46`). The script
reports branch counts, gate firings, order/top-1/set changes and the treated-molecule details.
