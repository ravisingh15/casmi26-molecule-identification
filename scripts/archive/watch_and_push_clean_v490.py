"""Watch for GPU slot 2 to finish and immediately push clean v490."""
import time
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v490-grandmaster-consensus"
DIR = "archive/kaggle_runs/kaggle_submission_v490_grandmaster_consensus"

api = KaggleApi()
api.authenticate()

print(f"Monitoring {KERNEL} to push clean version when slot frees...", flush=True)

while True:
    try:
        st = api.kernels_status(KERNEL)
        status = getattr(st, 'status', None)
        status_name = getattr(status, 'name', str(status))
        print(f"[{time.strftime('%H:%M:%S')}] {KERNEL} status: {status_name}", flush=True)
        if status_name in {"COMPLETE", "ERROR", "FAILED", "CANCELLED"}:
            print(f"Slot freed! Status is {status_name}. Pushing clean v490...", flush=True)
            res = api.kernels_push(DIR)
            print("Successfully pushed clean v490:", res, flush=True)
            break
    except Exception as e:
        print("Polling error:", e, flush=True)
    time.sleep(20)
