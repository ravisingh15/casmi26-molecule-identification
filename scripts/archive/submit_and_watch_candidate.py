"""Submit a verified kernel version to Kaggle competition and track until public score is returned."""
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

def submit_and_watch(kernel_slug: str, version: int, description: str, timeout_minutes: int = 45):
    api = KaggleApi()
    api.authenticate()
    
    print(f"[+] Submitting {kernel_slug} (version {version}) to {COMPETITION}...")
    print(f"[+] Description: {description}")
    
    res = api.competition_submit_code(
        "submission.csv",
        description,
        competition=COMPETITION,
        kernel=kernel_slug,
        kernel_version=version,
        quiet=False
    )
    print(f"[+] Submission response: {res}")
    
    sub_ref = getattr(res, "ref", None)
    print(f"[+] Tracking submission ref: {sub_ref} (timeout: {timeout_minutes}m)...")
    
    start_t = time.time()
    last_status = None
    
    while time.time() - start_t < timeout_minutes * 60:
        time.sleep(20)
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            # Match by ref or description
            if (sub_ref and getattr(s, "ref", None) == sub_ref) or (s.description == description and time.time() - start_t < 180):
                status_str = str(getattr(s, "status", ""))
                score = getattr(s, "public_score", None)
                if status_str != last_status or score is not None:
                    last_status = status_str
                    elapsed = int(time.time() - start_t)
                    print(f"[{time.strftime('%H:%M:%S')} - {elapsed//60}m{elapsed%60}s] Ref {s.ref} Status: {status_str} | Public Score: {score}", flush=True)
                
                has_real_score = (score is not None and str(score).strip() != "" and str(score).strip().lower() != "none")
                if has_real_score:
                    print(f"\n=======================================================")
                    print(f"  OFFICIAL PUBLIC LEADERBOARD SCORE: {score}")
                    print(f"=======================================================\n")
                    return score
                elif any(e in status_str.upper() for e in ["ERROR", "FAILED", "CANCELLED"]):
                    print(f"\n[!] Submission failed with status: {status_str}")
                    return None
                elif "COMPLETE" in status_str.upper():
                    print(f"[{time.strftime('%H:%M:%S')}] Status is COMPLETE, waiting for public score...", flush=True)
                break
                
    print("[!] Timed out waiting for submission scoring.")
    return None

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python3 submit_and_watch_candidate.py <kernel_slug> <version> <description>")
        sys.exit(1)
    k_slug = sys.argv[1]
    k_ver = int(sys.argv[2])
    k_desc = sys.argv[3]
    score = submit_and_watch(k_slug, k_ver, k_desc)
    if score is None:
        sys.exit(1)
