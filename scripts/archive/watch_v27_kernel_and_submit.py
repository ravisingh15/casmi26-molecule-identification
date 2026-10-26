"""Watch v27 Sovereign MIST Frontier kernel execution, download outputs, verify and submit to competition."""
import time, subprocess, sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_SLUG = "ravisinghiitbhu/casmi26-v27-sovereign-mist-frontier"
OUT_DIR = Path("archive/kaggle_runs/kaggle_submission_v27_sovereign_mist_frontier/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUBMISSION_DESC = "CASMI26 v27 Sovereign MIST Frontier (Tri-Engine Consensus + MIST Tree-Transformer + 5-Fold FPNet + LOTUS Prior)"

print(f"Monitoring {KERNEL_SLUG}...")
start_time = time.time()

while True:
    try:
        proc = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True, check=True)
        status_line = proc.stdout.strip()
        elapsed = int(time.time() - start_time)
        print(f"[{time.strftime('%H:%M:%S')}] {status_line} | Elapsed: {elapsed//60}m {elapsed%60}s", flush=True)
        
        if "COMPLETE" in status_line:
            print("\n[+] Kernel execution completed successfully! Downloading outputs...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)], check=True)
            sub_csv = OUT_DIR / "submission.csv"
            if sub_csv.exists() and sub_csv.stat().st_size > 0:
                print(f"[+] Found valid submission.csv ({sub_csv.stat().st_size:,} bytes).")
                print(f"[+] Submitting to {COMPETITION}...")
                sub_proc = subprocess.run([
                    "kaggle", "competitions", "submit",
                    "-c", COMPETITION,
                    "-f", str(sub_csv),
                    "-m", SUBMISSION_DESC
                ], capture_output=True, text=True, check=True)
                print(f"[+] Submission output: {sub_proc.stdout.strip()}")
                
                # Now monitor competition scoring
                print("\n[+] Monitoring competition scoring...")
                api = KaggleApi()
                api.authenticate()
                for _ in range(30):
                    subs = api.competition_submissions(COMPETITION)
                    for s in subs:
                        if s.description == SUBMISSION_DESC:
                            score = getattr(s, 'public_score', None)
                            print(f"[{time.strftime('%H:%M:%S')}] Status: {s.status} | Score: {score}")
                            if s.status in ['SubmissionStatus.COMPLETE', 'COMPLETE']:
                                print(f"\n==========================================")
                                print(f"FINAL COMPETITION SCORE: {score}")
                                print(f"==========================================")
                                sys.exit(0)
                            elif 'ERROR' in str(s.status) or 'FAILED' in str(s.status):
                                print(f"Submission evaluation failed: {s.error_description}")
                                sys.exit(1)
                    time.sleep(20)
            else:
                print(f"[-] Error: submission.csv not found or empty in {OUT_DIR}")
            break
        elif any(err in status_line for err in ["ERROR", "FAILED", "CANCELLED"]):
            print(f"\n[-] Kernel execution failed: {status_line}")
            logs = subprocess.run(["kaggle", "kernels", "logs", KERNEL_SLUG], capture_output=True, text=True)
            print("Last 50 lines of logs:")
            print("\n".join(logs.stdout.splitlines()[-50:]))
            break
    except Exception as e:
        print(f"Warning: {e}", flush=True)
    
    time.sleep(30)
