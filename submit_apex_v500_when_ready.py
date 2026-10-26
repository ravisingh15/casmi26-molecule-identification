"""Monitor ravisinghiitbhu/casmi26-apex-v500-sovereign-gold and submit immediately when complete."""
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v500-sovereign-gold"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v500 Sovereign Gold (Clean A+B + NP Prior 1.5 + Consensus Shield + Formula Diversify + Dense Backfill + C3R3)"

api = KaggleApi()
api.authenticate()

print(f"Monitoring {KERNEL} to submit upon completion...", flush=True)

while True:
    try:
        st = api.kernels_status(KERNEL)
        status = getattr(st, 'status', None)
        status_name = getattr(status, 'name', str(status))
        print(f"[{time.strftime('%H:%M:%S')}] {KERNEL} status: {status_name}", flush=True)
        if status_name == "COMPLETE":
            print("Kernel execution completed successfully! Submitting directly to competition...", flush=True)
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
        elif status_name in {"ERROR", "FAILED", "CANCELLED"}:
            print(f"Kernel terminated with status: {status_name}", flush=True)
            sys.exit(1)
    except Exception as e:
        print("Polling error:", e, flush=True)
    time.sleep(30)
