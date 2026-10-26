# casmi26-dreamsfp-d2

DreamsFP D2: a DreaMS backbone fine-tuned to predict the 10,226-bit casmi26 fingerprint from an MS/MS spectrum. It is used
as an extra member of the PubChem-channel fingerprint bank in our CASMI26 notebooks (v16 and later).

| File | SHA256 |
|---|---|
| `dreamsfp_d2.pt` | `262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6` |
| `dreams_model.py` | `5c09c3d22e8d2c09678b796cb1d57a449442437847e094f49f6ed2619a73a83c` (same file as `casmi26-v4b-models/code/casmi/dreams_model.py`) |

**Loading.** `dreams_model.patch_fpnet_load_model()` makes `casmi.fpnet.load_model` / `fpnet.ModelBank` accept this
checkpoint next to FPNet checkpoints. `dreams_model.load_dreams_fp(path)` loads it directly.

**Training (reproducible).** The training code is public in
[ahmedberatozer/casmi26-training-code](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code), MIT. The trainer
is `dreams_ft/train_dreams_fp.py`; logs are `dreams_ft/logs/d2_p100_60k.txt` and `d2_p100_60k_summary.json`; the arguments are
recorded in `dreams_ft/runs.jsonl` (line 11). Which of the two trainer copies ran (`train_dreams_fp.py` or
`review_fixes/train_dreams_fp.py`) was not logged. They differ only in the kill-rule check, which did not fire here (np-dev
above 0.53 at step 10,000). The run was resumed in segments of at most 420 minutes:

```
python work/analysis/dreams_ft/train_dreams_fp.py --name d2_p100_60k --steps 60000 --bs 128 --n_peaks 100 --seed 12 \
       --attn_bf16 --save_every 4000 --resume --final_eval --max_minutes 420 --mem_cap_gb 16
```

The other arguments were at their defaults:
- lr: backbone 3e-5, head 3e-4.
- warm-up 1000, EMA 0.999, K 63.
- `neg_arm control`, which keeps the negatives holdout-clean.

The saved file is the EMA weights at the best validation step. Best validation: np-dev 0.651, np-dev merged 0.702, nplib 0.632.

**Data.**
- Positives come from train-fold structures only; the holdout folds np, nplib, syn, plusk and twin are never seen.
- Inputs are the public `ahmedberatozer/casmi26-spec-cache` and `ahmedberatozer/casmi26-v2-pool`, both derived only from the
  competition `train.parquet`.
- The base weights are the official DreaMS self-supervised checkpoint (Bushuiev et al., Nat Biotechnol 2025; Zenodo 10997887,
  CC BY 4.0; Hugging Face `roman-bushuiev/DreaMS`, MIT).

**Licence.** Our code is MIT. The weights are derived from DreaMS; see LICENSE-NOTICE.txt and keep the DreaMS attribution.
