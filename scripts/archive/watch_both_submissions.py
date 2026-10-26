"""Watch both v40 (57622870) and v41 (57621546) submissions until scored."""
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
WATCH_REFS = [57621546, 57622870, 57626140]

api = KaggleApi()
api.authenticate()

print(f"Monitoring competition submissions: {WATCH_REFS}...", flush=True)

finished = {}
last_status = {}
last_heartbeat = {}
start_t = time.time()

while len(finished) < len(WATCH_REFS) and time.time() - start_t < 180 * 60:
    subs = api.competition_submissions(COMPETITION)
    for s in subs:
        ref = getattr(s, "ref", None)
        if ref in WATCH_REFS and ref not in finished:
            status_str = str(getattr(s, "status", ""))
            score = getattr(s, "public_score", "")
            has_score = (score is not None and str(score).strip() != "" and str(score).strip().lower() != "none")
            
            key = f"{ref}_{status_str}_{score}"
            now = time.time()
            # Print if status/score changed OR at least every 5 minutes as heartbeat
            if key != last_status.get(ref) or (now - last_heartbeat.get(ref, 0) > 300):
                last_status[ref] = key
                last_heartbeat[ref] = now
                elapsed = int(now - start_t)
                desc = getattr(s, "description", "")[:50]
                print(f"[{time.strftime('%H:%M:%S')} - +{elapsed//60}m{elapsed%60}s] Ref {ref} ({desc}): Status={status_str} | PublicScore={score}", flush=True)
            
            if has_score:
                print(f"\n[+] SCORED! Ref {ref}: {score}\n", flush=True)
                finished[ref] = score
            elif any(e in status_str.upper() for e in ["ERROR", "FAILED", "CANCELLED"]):
                print(f"\n[!] FAILED! Ref {ref}: {status_str}\n", flush=True)
                finished[ref] = status_str
                
    time.sleep(25)

print(f"All submissions completed or timed out: {finished}", flush=True)
