"""Watch active submission ref until public score is populated."""
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

def watch_submission(sub_ref: int, timeout_minutes: int = 45):
    api = KaggleApi()
    api.authenticate()
    print(f"Watching submission ref {sub_ref}...", flush=True)
    start_t = time.time()
    last_status = None
    
    while time.time() - start_t < timeout_minutes * 60:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if getattr(s, "ref", None) == sub_ref:
                status_str = str(getattr(s, "status", ""))
                score = getattr(s, "public_score", "")
                has_score = (score is not None and str(score).strip() != "" and str(score).strip().lower() != "none")
                
                if status_str != last_status or has_score:
                    last_status = status_str
                    elapsed = int(time.time() - start_t)
                    print(f"[{time.strftime('%H:%M:%S')} - {elapsed//60}m{elapsed%60}s] Ref {s.ref} Status: {status_str} | Public Score: {score}", flush=True)
                
                if has_score:
                    print(f"\n=======================================================")
                    print(f"  OFFICIAL PUBLIC LEADERBOARD SCORE: {score}")
                    print(f"=======================================================\n")
                    return score
                elif any(e in status_str.upper() for e in ["ERROR", "FAILED", "CANCELLED"]):
                    print(f"\n[!] Submission failed with status: {status_str}")
                    return None
                break
        time.sleep(20)
    print("[!] Watcher timed out.")
    return None

if __name__ == "__main__":
    ref = int(sys.argv[1]) if len(sys.argv) > 1 else 57621546
    watch_submission(ref)
