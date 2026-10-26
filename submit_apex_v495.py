"""Monitor ravisinghiitbhu/casmi26-apex-v495-sovereign-consensus and submit when ready."""
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v495-sovereign-consensus"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v495 Sovereign Consensus (D2 Bank + C3R3 + POP015) | Global #1 Target"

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
        # Check if previous submission is still running
        existing = api.competition_submissions(COMPETITION)
        pending = [s for s in existing if "PENDING" in str(s.status)]
        if pending:
            print(f"Previous submission {pending[0].ref} still PENDING. Waiting for it to finish before submitting...", flush=True)
            time.sleep(30)
            continue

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
