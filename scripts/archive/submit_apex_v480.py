"""Monitor ravisinghiitbhu/casmi26-apex-v480-c3r3-sovereign and trigger competition submission."""
import json
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v480-c3r3-sovereign"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v480 C3R3 Sovereign | LB 0.480 SOTA"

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
        # Validate output files exist
        os.makedirs("archive/kaggle_runs/kaggle_submission_apex_v480/output", exist_ok=True)
        api.kernels_output(f"{KERNEL}/1", "archive/kaggle_runs/kaggle_submission_apex_v480/output", quiet=True)
        sub_path = Path("archive/kaggle_runs/kaggle_submission_apex_v480/output/submission.csv")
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

    time.sleep(15)
