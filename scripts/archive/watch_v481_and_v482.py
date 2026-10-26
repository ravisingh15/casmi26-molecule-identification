"""Monitor active submissions v481 (57467819) and v482 (57469801) every 10 minutes (600s)."""
import os
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
REFS = {
    57467819: "v481 (NP Prior 1.5)",
    57469801: "v482 (Fold-Safe + NP Prior)",
    57472797: "v483 (Honest Rows + Fold-Safe + NP Prior)"
}
INTERVAL = 600  # 10 minutes

api = KaggleApi()
api.authenticate()

print(f"Monitoring competition submissions {list(REFS.keys())} every {INTERVAL}s (10m)...", flush=True)

while True:
    try:
        subs = api.competition_submissions(COMPETITION)
        pending = 0
        for s in subs:
            if s.ref in REFS:
                tag = REFS[s.ref]
                status_str = getattr(s.status, "name", str(s.status)).rsplit(".", 1)[-1]
                score = getattr(s, "public_score", "")
                print(f"[{time.strftime('%H:%M:%S')}] {tag} (Ref {s.ref}) | Status: {status_str} | Score: {score}", flush=True)
                if status_str == "PENDING":
                    pending += 1
                elif status_str == "COMPLETE":
                    print(f"*** {tag} (Ref {s.ref}) COMPLETED! Score: {score}! ***", flush=True)
        if pending == 0:
            print("All monitored submissions have finished evaluation!", flush=True)
            break
    except Exception as e:
        print(f"Error checking submissions: {e}", flush=True)

    print(f"Sleeping {INTERVAL}s (10 min) until next status check...", flush=True)
    time.sleep(INTERVAL)
