"""Monitor active competition submissions 57483531 (v600) and 57483631 (v650) until complete."""
import socket
import time
from kaggle.api.kaggle_api_extended import KaggleApi

socket.setdefaulttimeout(30)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
TARGET_SUBS = {57483531: "v600", 57483631: "v650"}

api = KaggleApi()
api.authenticate()

print(f"Monitoring active submissions {TARGET_SUBS}...", flush=True)

completed = set()

while len(completed) < len(TARGET_SUBS):
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref in TARGET_SUBS:
                name = TARGET_SUBS[s.ref]
                st = getattr(s.status, "name", str(s.status)).rsplit(".", 1)[-1]
                score = getattr(s, "public_score", "")
                print(f"[{time.strftime('%H:%M:%S')}] {name} (Ref {s.ref}) | Status: {st} | Score: {score}", flush=True)
                if st == "COMPLETE" and s.ref not in completed:
                    print(f"*** {name} (Ref {s.ref}) SCORING COMPLETE! Final Public Score: {score}! ***", flush=True)
                    completed.add(s.ref)
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Polling error: {e}", flush=True)

    time.sleep(60)

print(f"All target submissions completed: {completed}", flush=True)
