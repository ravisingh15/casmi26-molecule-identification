"""Monitor ravisinghiitbhu/casmi26-apex-v483-honestrows and trigger competition submission."""
import json
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v483-honestrows"
OUTPUT_DIR = "archive/kaggle_runs/kaggle_submission_v483_honestrows/output"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v483 (Honest Rows Engine 2 + Fold-Safe FPNet Ensemble + NP Prior 1.5)"

api = KaggleApi()
api.authenticate()

print(f"Monitoring {KERNEL}...", flush=True)

while True:
    status_obj = api.kernels_status(KERNEL)
    status = getattr(status_obj, "status", str(status_obj))
    name = getattr(status, "name", str(status)).rsplit(".", 1)[-1]
    print(f"[{time.strftime('%H:%M:%S')}] Status: {name}", flush=True)

    if name == "COMPLETE":
        print("Kernel execution completed successfully! Preparing competition submission...", flush=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        api.kernels_output(f"{KERNEL}/2", OUTPUT_DIR, quiet=True)
        sub_path = Path(OUTPUT_DIR) / "submission.csv"
        if not sub_path.exists():
            print("ERROR: submission.csv not found in output!", flush=True)
            sys.exit(1)
        print(f"Found submission.csv ({sub_path.stat().st_size} bytes). Submitting to competition...", flush=True)
        try:
            receipt = api.competition_submit_code(
                "submission.csv",
                MESSAGE,
                competition=COMPETITION,
                kernel=KERNEL,
                kernel_version=2,
                quiet=False
            )
            print("Competition submission successful!", str(receipt), flush=True)
            sys.exit(0)
        except Exception as e:
            print("Submission error:", e, flush=True)
            sys.exit(1)

    elif name in {"ERROR", "FAILED", "CANCELLED"}:
        print(f"Kernel failed with status: {name}", flush=True)
        sys.exit(1)

    time.sleep(30)
