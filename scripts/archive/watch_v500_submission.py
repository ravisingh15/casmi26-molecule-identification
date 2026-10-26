"""Monitor all submissions for the new v500 submission and track its scoring progress."""
import socket
import time
from kaggle.api.kaggle_api_extended import KaggleApi

socket.setdefaulttimeout(30)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

api = KaggleApi()
api.authenticate()

print("Scanning recent competition submissions...", flush=True)

while True:
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs[:5]:
            st = getattr(s.status, "name", str(s.status)).rsplit(".", 1)[-1]
            score = getattr(s, "public_score", "")
            desc = getattr(s, "description", "")[:50]
            print(f"[{time.strftime('%H:%M:%S')}] Ref {s.ref} | Status: {st} | Score: {score} | Desc: {desc}", flush=True)
            if "v500" in desc.lower() and st == "COMPLETE":
                print(f"*** v500 SUBMISSION COMPLETED WITH SCORE: {score}! ***", flush=True)
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Polling error: {e}", flush=True)

    time.sleep(60)
