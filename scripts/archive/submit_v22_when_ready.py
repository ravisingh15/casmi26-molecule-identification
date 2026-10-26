"""Monitor ravisinghiitbhu/casmi26-v22-n1-challenger and submit to competition."""
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-v22-n1-challenger"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 v22 N1 Challenger (Public 0.463 Frontier | Clean N1 Proxy + E2R2)"

api = KaggleApi()
api.authenticate()

print(f"Monitoring {KERNEL}...", flush=True)

while True:
    try:
        status_obj = api.kernels_status(KERNEL)
        status = getattr(status_obj, "status", str(status_obj))
        name = getattr(status, "name", str(status)).rsplit(".", 1)[-1]
        print(f"[{time.strftime('%H:%M:%S')}] Status: {name}", flush=True)

        if name == "COMPLETE":
            print("Kernel execution completed successfully! Preparing competition submission...", flush=True)
            out_dir = Path("archive/kaggle_runs/kaggle_submission_v22_n1_challenger/output")
            out_dir.mkdir(parents=True, exist_ok=True)
            api.kernels_output(f"{KERNEL}/1", str(out_dir), quiet=True)
            sub_path = out_dir / "submission.csv"
            if not sub_path.exists():
                print("ERROR: submission.csv not found in output!", flush=True)
                sys.exit(1)
            print(f"Found submission.csv ({sub_path.stat().st_size} bytes). Submitting to competition...", flush=True)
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

        elif name in {"ERROR", "FAILED", "CANCELLED"}:
            print(f"Kernel failed with status: {name}", flush=True)
            sys.exit(1)

    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Exception: {e}", flush=True)

    time.sleep(30)
