"""Monitor ravisinghiitbhu/casmi26-apex-v850-tri-engine-consensus and submit when complete."""
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "ravisinghiitbhu/casmi26-apex-v850-tri-engine-consensus"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "CASMI26 Apex v850 Tri-Engine Consensus (D2 Bank + GL 1.0/ICE 0.5 + Alpha 0.65 + rel>165)"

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
        try:
            receipt = api.competition_submit_code(
                "submission.csv",
                MESSAGE,
                competition=COMPETITION,
                kernel=KERNEL,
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
