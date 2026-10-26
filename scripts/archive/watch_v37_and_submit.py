"""Monitor casmi26-v37-sovereign-isomer-metfrag kernel, download outputs, verify and submit."""
import time, subprocess, sys, json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_SLUG = "ravisinghiitbhu/casmi26-v37-sovereign-isomer-metfrag"
OUT_DIR = Path("archive/kaggle_runs/kaggle_submission_v37_sovereign_isomer_metfrag/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUBMISSION_DESC = "CASMI26 v37 Sovereign Isomer MetFrag (MetFrag Isomer Rescorer + Calibrated Outlier Promotion + MIST • Control)"

api = KaggleApi()
api.authenticate()

print(f"Monitoring {KERNEL_SLUG}...")
start_time = time.time()

while True:
    try:
        proc = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True, check=True)
        status_line = proc.stdout.strip().replace("KernelWorkerStatus.", "")
        elapsed = int(time.time() - start_time)
        print(f"[{time.strftime('%H:%M:%S')}] {KERNEL_SLUG}: {status_line} | Elapsed: {elapsed//60}m {elapsed%60}s", flush=True)
        
        if "COMPLETE" in status_line:
            print("\n[+] v37 Kernel execution completed successfully! Downloading outputs...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR), "--file-pattern", ".*\\.(csv|json)", "--page-size", "200"], check=True)
            sub_csv = OUT_DIR / "submission.csv"
            audit_file = OUT_DIR / "v37_metfrag_audit.json"
            control_csv = OUT_DIR / "submission_pre_v37.csv"
            
            if sub_csv.exists() and sub_csv.stat().st_size > 0:
                print(f"[+] Found valid submission.csv ({sub_csv.stat().st_size:,} bytes).")
                if audit_file.exists():
                    audit_data = json.loads(audit_file.read_text())
                    print(f"[+] MetFrag v37 Audit: {json.dumps({k: audit_data[k] for k in audit_data if k != 'audit_details'}, indent=2)}")
                if control_csv.exists():
                    print(f"[+] Verified preserved control ({control_csv.stat().st_size:,} bytes).")
                
                print(f"[+] Submitting notebook-backed code submission (version 1) to {COMPETITION}...")
                sub_res = api.competition_submit_code(
                    'submission.csv',
                    SUBMISSION_DESC,
                    competition=COMPETITION,
                    kernel=KERNEL_SLUG,
                    kernel_version=1
                )
                print(f"[+] Submission response: {sub_res}")
                print(f"[+] Successfully submitted v37 to competition! Tracking scoring queue...")
                
                # Monitor scoring
                sub_ref = getattr(sub_res, 'ref', None)
                for _ in range(300):
                    time.sleep(20)
                    subs = api.competition_submissions(COMPETITION)
                    for s in subs:
                        if s.description == SUBMISSION_DESC or (sub_ref and s.ref == sub_ref):
                            stat = str(s.status)
                            score = getattr(s, 'public_score', None)
                            print(f"[{time.strftime('%H:%M:%S')}] Sub {s.ref} status: {stat} | score: {score}", flush=True)
                            if stat.upper() in ["COMPLETE", "SUCCESS", "SCORED"] or score is not None:
                                print(f"\n=======================================================")
                                print(f"  CASMI26 v37 PUBLIC LEADERBOARD SCORE: {score}")
                                print(f"=======================================================\n")
                                sys.exit(0)
                            elif "ERROR" in stat.upper() or "FAILED" in stat.upper():
                                print(f"[!] Submission failed with status {stat}")
                                sys.exit(1)
                sys.exit(0)
            else:
                print(f"[!] Error: submission.csv not found or empty in {OUT_DIR}!")
                sys.exit(1)
        elif "ERROR" in status_line or "FAILED" in status_line:
            print(f"\n[!] Kernel execution failed with status: {status_line}")
            sys.exit(1)
            
    except Exception as e:
        print(f"[!] Polling warning: {e}", flush=True)
        
    time.sleep(30)
