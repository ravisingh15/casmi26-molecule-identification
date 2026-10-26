"""Monitor ravisinghiitbhu/casmi26-apex-v481-npprior and trigger competition submission."""
import json
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v481-np-prior"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v481 (v480 + Natural Product Knowledge Prior NP_BONUS=1.5 | Clean A+B Bank)"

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
        os.makedirs("archive/kaggle_runs/kaggle_submission_v481_npprior/output", exist_ok=True)
        api.kernels_output(f"{KERNEL}/1", "archive/kaggle_runs/kaggle_submission_v481_npprior/output", quiet=True)
        sub_path = Path("archive/kaggle_runs/kaggle_submission_v481_npprior/output/submission.csv")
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
                kernel_version=1,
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

    time.sleep(20)
