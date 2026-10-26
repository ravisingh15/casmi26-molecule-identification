# Notebooks

```
notebooks/
├── casmi26-v41-neural025-reproduction/   frozen base (public LB 0.466)
├── casmi26-v46-submit/                   active submission kernel
└── archive/
    ├── public/                           public/community notebooks kept for reference
    └── versions/                         v38–v46 development notebooks
```

Each active kernel folder contains:

- `<kernel>.ipynb` — generated notebook (do not hand-edit);
- `kernel-metadata.json` — Kaggle push metadata;
- `build_manifest.json` — source hashes, builder changes and output hash.

## Active notebooks

| Kernel | Built by | Purpose |
|---|---|---|
| `casmi26-v41-neural025-reproduction` | historical | Frozen reference implementation; base payload for `v46`. |
| `casmi26-v46-submit` | [`pipelines/build_v46_submit.py`](../pipelines/build_v46_submit.py) | Active submission: v41 + popularity-gated aggressive PubChem slots. |

Rebuild and verify:

```bash
python pipelines/build_v46_submit.py          # write notebook + metadata + manifest
python pipelines/build_v46_submit.py --check  # byte-identical check
```

`v46` embeds `v41` as a base64 frozen payload. The builder edits frozen cell 43, re-encodes the payload and
updates the pinned SHA. It refuses to run if the expected source line is missing or ambiguous, and it compiles
both the outer and inner notebooks before writing.

## Archive

Archived notebooks preserve experiments and public baselines. Their builders live in
[`pipelines/archive/`](../pipelines/archive/); some still reference the frozen audit outputs used at the time.
Do not edit archived notebooks unless intentionally reconstructing history.
