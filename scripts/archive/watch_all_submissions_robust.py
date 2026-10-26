"""Robust watcher for active submission v483 and v490 kernel."""
import socket
import time
from kaggle.api.kaggle_api_extended import KaggleApi

socket.setdefaulttimeout(30)

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUB_REF = 57472797  # v483
KERNEL_SLUG = "ravisinghiitbhu/casmi26-apex-v490-grandmaster-consensus"

api = KaggleApi()
api.authenticate()

print(f"Monitoring submission {SUB_REF} and kernel {KERNEL_SLUG}...", flush=True)

while True:
    try:
        # Check v483 submission
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref == SUB_REF:
                st = getattr(s.status, "name", str(s.status)).rsplit(".", 1)[-1]
                score = getattr(s, "public_score", "")
                print(f"[{time.strftime('%H:%M:%S')}] v483 (Ref {SUB_REF}) | Status: {st} | Score: {score}", flush=True)
                if st == "COMPLETE":
                    print(f"*** v483 COMPLETED! Score: {score}! ***", flush=True)
                    break
        
        # Check v490 kernel status
        kst = api.kernels_status(KERNEL_SLUG)
        k_status = getattr(kst, "status", str(kst))
        k_name = getattr(k_status, "name", str(k_status)).rsplit(".", 1)[-1]
        print(f"[{time.strftime('%H:%M:%S')}] {KERNEL_SLUG} | Status: {k_name}", flush=True)

    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Polling error: {e}", flush=True)

    time.sleep(60)
