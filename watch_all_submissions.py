"""Monitor all active Kaggle submissions and alert on score updates."""
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MIN_REF = 57423310

api = KaggleApi()
api.authenticate()

print(f"Monitoring all submissions with ref >= {MIN_REF}...", flush=True)

while True:
    try:
        submissions = api.competition_submissions(COMPETITION)
        pending_count = 0
        for sub in submissions:
            if sub.ref >= MIN_REF:
                status = getattr(sub, "status", str(sub))
                status_str = getattr(status, "name", str(status)).rsplit(".", 1)[-1]
                score = getattr(sub, "public_score", "")
                print(f"[{time.strftime('%H:%M:%S')}] Ref {sub.ref} | Status: {status_str} | Score: {score} | {sub.description[:45]}", flush=True)
                if status_str == "PENDING":
                    pending_count += 1
                elif status_str == "COMPLETE":
                    print(f"*** COMPLETED: Ref {sub.ref} Score: {score}! ***", flush=True)
        if pending_count == 0:
            print("All active submissions are complete!", flush=True)
            break
    except Exception as e:
        print(f"Error checking: {e}", flush=True)
    time.sleep(45)
