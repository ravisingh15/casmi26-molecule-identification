"""Watch submission 57423310 and report the public score once complete."""
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

TARGET_REF = 57423310
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

api = KaggleApi()
api.authenticate()

print(f"Monitoring submission {TARGET_REF}...", flush=True)

while True:
    try:
        submissions = api.competition_submissions(COMPETITION)
        for sub in submissions:
            if sub.ref == TARGET_REF:
                status = getattr(sub, "status", str(sub))
                status_str = getattr(status, "name", str(status)).rsplit(".", 1)[-1]
                score = getattr(sub, "public_score", None)
                print(f"[{time.strftime('%H:%M:%S')}] Status: {status_str} | Public Score: {score}", flush=True)
                if status_str == "COMPLETE":
                    print(f"SUCCESS: Submission {TARGET_REF} completed with Public Score: {score}!", flush=True)
                    sys.exit(0)
                elif status_str in {"ERROR", "FAILED", "CANCELLED"}:
                    print(f"FAILURE: Submission {TARGET_REF} ended with status: {status_str}", flush=True)
                    sys.exit(1)
                break
    except Exception as e:
        print(f"Check error: {e}", flush=True)
    time.sleep(30)
