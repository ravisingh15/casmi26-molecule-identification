"""Watch for GPU slot to free up, then push and monitor v482."""
import subprocess
import time
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_V481 = "ravisinghiitbhu/casmi26-apex-v481-np-prior"
KERNEL_V482 = "ravisinghiitbhu/casmi26-apex-v482-foldsafe"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v482 (v481 + Fold-Safe FPNet Ensemble + NP Prior)"

api = KaggleApi()
api.authenticate()

print(f"Waiting for {KERNEL_V481} to finish before pushing v482...", flush=True)

# Step 1: Wait for v481 to complete
while True:
    try:
        st = api.kernels_status(KERNEL_V481)
        name = getattr(st, "status", str(st)).name if hasattr(st, "status") else str(st)
        name = name.rsplit(".", 1)[-1]
        print(f"[{time.strftime('%H:%M:%S')}] {KERNEL_V481} Status: {name}", flush=True)
        if name in {"COMPLETE", "ERROR", "FAILED", "CANCELLED"}:
            break
    except Exception as e:
        print(f"Error checking {KERNEL_V481}: {e}", flush=True)
    time.sleep(20)

print(f"[{time.strftime('%H:%M:%S')}] GPU slot freed! Pushing {KERNEL_V482}...", flush=True)

# Step 2: Push v482
pushed = False
for attempt in range(10):
    try:
        res = subprocess.check_output(["kaggle", "kernels", "push", "-p", "archive/kaggle_runs/kaggle_submission_v482_foldsafe"]).decode()
        print(f"Push output: {res.strip()}", flush=True)
        if "successfully pushed" in res:
            pushed = True
            break
    except Exception as e:
        print(f"Push attempt {attempt+1} failed: {e}. Retrying in 15s...", flush=True)
    time.sleep(15)

if not pushed:
    print("Failed to push v482 after 10 attempts.", flush=True)
    sys.exit(1)

print(f"[{time.strftime('%H:%M:%S')}] Successfully pushed {KERNEL_V482}! Monitoring execution...", flush=True)
