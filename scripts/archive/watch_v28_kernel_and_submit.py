"""Watch v27 submission evaluation & v28 Dual Polarity MIST Frontier kernel execution, then submit v28."""
import time, subprocess, sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_SLUG = "ravisinghiitbhu/casmi26-v28-dual-polarity-mist-frontier"
OUT_DIR = Path("archive/kaggle_runs/kaggle_submission_v28_dual_polarity_mist/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUBMISSION_DESC = "CASMI26 v28 Dual Polarity MIST Frontier (Dual-Polarity Neutral Mass Consensus + MIST Tree-Transformer + Unconditional Intra-Formula Reranking)"
V27_REF = 57557368

api = KaggleApi()
api.authenticate()

print(f"Monitoring v27 (Ref: {V27_REF}) and v28 ({KERNEL_SLUG})...")
start_time = time.time()
v27_logged = False

while True:
    try:
        # Check v27 submission status
        if not v27_logged:
            subs = api.competition_submissions(COMPETITION)
            for s in subs:
                if s.ref == V27_REF:
                    score = getattr(s, 'public_score', None)
                    err = getattr(s, 'error_description', None)
                    if str(s.status) in ['SubmissionStatus.COMPLETE', 'COMPLETE']:
                        print(f"\n=======================================================")
                        print(f"[v27 SUBMISSION COMPLETED] Score: {score}")
                        print(f"=======================================================\n", flush=True)
                        v27_logged = True
                    elif any(k in str(s.status) for k in ['ERROR', 'FAILED']):
                        print(f"\n[v27 FAILED] Error: {err}\n", flush=True)
                        v27_logged = True
                    else:
                        print(f"[{time.strftime('%H:%M:%S')}] v27 Sub Status: {s.status}", flush=True)
                        
        # Check v28 kernel commit status
        proc = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True, check=True)
        status_line = proc.stdout.strip()
        elapsed = int(time.time() - start_time)
        print(f"[{time.strftime('%H:%M:%S')}] v28: {status_line} | Elapsed: {elapsed//60}m {elapsed%60}s", flush=True)
        
        if "COMPLETE" in status_line:
            print("\n[+] v28 Kernel execution completed successfully! Downloading outputs...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)], check=True)
            sub_csv = OUT_DIR / "submission.csv"
            if sub_csv.exists() and sub_csv.stat().st_size > 0:
                print(f"[+] Found valid submission.csv ({sub_csv.stat().st_size:,} bytes).")
                print(f"[+] Submitting notebook-backed submission (version 2) to {COMPETITION}...")
                sub_res = api.competition_submit_code(
                    'submission.csv',
                    SUBMISSION_DESC,
                    competition=COMPETITION,
                    kernel=KERNEL_SLUG,
                    kernel_version=2
                )
                print(f"[+] Submission response: {sub_res}")
                print(f"[+] Successfully submitted v28 to competition!")
                sys.exit(0)
            else:
                print(f"[-] Error: submission.csv not found or empty in {OUT_DIR}")
                sys.exit(1)
        elif any(err in status_line for err in ["ERROR", "FAILED", "CANCELLED"]):
            print(f"\n[-] v28 Kernel execution failed: {status_line}")
            sys.exit(1)
            
    except Exception as exc:
        print(f"Poll warning: {exc}")
        
    time.sleep(20)
