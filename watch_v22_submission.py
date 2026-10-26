"""Poll Kaggle submission 57512756 until COMPLETE."""
import time
from kaggle.api.kaggle_api_extended import KaggleApi

TARGET_REF = 57512756
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

api = KaggleApi()
api.authenticate()

print(f"Monitoring submission {TARGET_REF} scoring rerun...", flush=True)

while True:
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref == TARGET_REF:
                st = getattr(s.status, "name", str(s.status)).rsplit(".", 1)[-1]
                score = getattr(s, "public_score", "")
                print(f"[{time.strftime('%H:%M:%S')}] Ref {TARGET_REF} | Status: {st} | Score: {score}", flush=True)
                if st == "COMPLETE":
                    print(f"*** SUBMISSION {TARGET_REF} COMPLETE! Public Score: {score} ***", flush=True)
                    exit(0)
                elif st in {"ERROR", "FAILED"}:
                    print(f"*** SUBMISSION {TARGET_REF} FAILED! ***", flush=True)
                    exit(1)
                break
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Polling error: {e}", flush=True)

    time.sleep(120)
