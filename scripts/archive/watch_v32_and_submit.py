"""Monitor casmi26-v32-clean-mist-frontier kernel, download outputs, verify and submit."""
import time, subprocess, sys, json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_SLUG = "ravisinghiitbhu/casmi26-v32-clean-mist-frontier"
OUT_DIR = Path("archive/kaggle_runs/kaggle_submission_v32_clean_mist/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUBMISSION_DESC = "CASMI26 v32 Clean MIST Frontier (Priority 1: Integrated MIST Treatment • Pure 0.464 Control • Authoritative Final Pass)"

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
            print("\n[+] v32 Kernel execution completed successfully! Downloading outputs...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR), "--file-pattern", ".*\\.(csv|json)"], check=True)
            sub_csv = OUT_DIR / "submission.csv"
            audit_file = OUT_DIR / "mist_treatment_audit.json"
            control_csv = OUT_DIR / "submission_base_0464.csv"
            
            if sub_csv.exists() and sub_csv.stat().st_size > 0:
                print(f"[+] Found valid submission.csv ({sub_csv.stat().st_size:,} bytes).")
                if audit_file.exists():
                    audit_data = json.loads(audit_file.read_text())
                    print(f"[+] MIST Treatment Audit: {json.dumps(audit_data, indent=2)}")
                if control_csv.exists():
                    print(f"[+] Verified preserved 0.464 control ({control_csv.stat().st_size:,} bytes).")
                
                print(f"[+] Submitting notebook-backed code submission (version 1) to {COMPETITION}...")
                sub_res = api.competition_submit_code(
                    'submission.csv',
                    SUBMISSION_DESC,
                    competition=COMPETITION,
                    kernel=KERNEL_SLUG,
                    kernel_version=1
                )
                print(f"[+] Submission response: {sub_res}")
                print(f"[+] Successfully submitted v32 to competition! Tracking scoring queue...")
                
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
                            if 'COMPLETE' in stat:
                                print(f"\n==========================================")
                                print(f"*** FINAL COMPETITION SCORE: {score} ***")
                                print(f"==========================================")
                                sys.exit(0)
                            elif any(k in stat for k in ['ERROR', 'FAILED']):
                                print(f"[-] Submission failed: {s.error_description}")
                                sys.exit(1)
                sys.exit(0)
            else:
                print(f"[-] Error: submission.csv not found or empty in {OUT_DIR}")
                sys.exit(1)
        elif any(err in status_line for err in ["ERROR", "FAILED", "CANCELLED"]):
            print(f"\n[-] v32 Kernel execution failed: {status_line}")
            logs = subprocess.run(["kaggle", "kernels", "logs", KERNEL_SLUG], capture_output=True, text=True)
            print("Last 50 lines of logs:")
            print("\n".join(logs.stdout.splitlines()[-50:]))
            sys.exit(1)
            
    except Exception as exc:
        print(f"Poll warning: {exc}", flush=True)
        
    time.sleep(30)
