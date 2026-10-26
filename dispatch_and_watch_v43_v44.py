"""Automated orchestrator for v43 (w=0.15) and v44 (w=0.35) submissions.

Monitors both kernels on Kaggle, submits each upon completion, and tracks
official public leaderboard scores.
"""
import json
import os
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parent
AUDIT_DIR = ROOT / "audits/2026-10-25-recovery"

KERNELS = {
    "v43": {
        "slug": "ravisinghiitbhu/casmi26-v43-neural015",
        "weight": 0.15,
        "description": "CASMI26 v43 Neural Reranker 0.15 (Rank-1 Shielded Baseline + Neural Rerank • w=0.15)",
        "version": 1,
    },
    "v44": {
        "slug": "ravisinghiitbhu/casmi26-v44-neural035",
        "weight": 0.35,
        "description": "CASMI26 v44 Neural Reranker 0.35 (Rank-2 Contested Baseline + Neural Rerank • w=0.35)",
        "version": 1,
    }
}


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def wait_for_kernel(api: KaggleApi, slug: str, timeout_min: int = 45) -> bool:
    log(f"Waiting for kernel {slug} to complete (timeout {timeout_min}m)...")
    start_t = time.time()
    last_status = None
    while time.time() - start_t < timeout_min * 60:
        try:
            status_obj = api.kernels_status(slug)
            status_str = getattr(status_obj, "status", str(status_obj))
            status_name = getattr(status_str, "name", str(status_str)).rsplit(".", 1)[-1]
            elapsed = int(time.time() - start_t)
            
            if status_name != last_status or elapsed % 120 < 15:
                last_status = status_name
                log(f"Kernel {slug} status: {status_name} (+{elapsed // 60}m{elapsed % 60}s)")
                
            if status_name == "COMPLETE":
                log(f"[+] Kernel {slug} execution COMPLETE!")
                return True
            elif status_name in {"ERROR", "FAILED", "CANCELLED"}:
                log(f"[!] Kernel {slug} finished with error status: {status_name}")
                return False
        except Exception as e:
            log(f"[!] Warning polling kernel {slug}: {e}")
        time.sleep(15)
        
    log(f"[!] Kernel {slug} timed out after {timeout_min} minutes.")
    return False


def submit_and_track_score(api: KaggleApi, slug: str, version: int, description: str, timeout_min: int = 45):
    log(f"Submitting {slug} (ver {version}) to {COMPETITION}...")
    log(f"Description: {description}")
    
    try:
        res = api.competition_submit_code(
            "submission.csv",
            description,
            competition=COMPETITION,
            kernel=slug,
            kernel_version=version,
            quiet=False
        )
        log(f"Submission API response: {res}")
        sub_ref = getattr(res, "ref", None)
    except Exception as e:
        log(f"[!] Exception during competition_submit_code: {e}")
        # Find the latest submission ref matching description
        subs = api.competition_submissions(COMPETITION)
        sub_ref = None
        for s in subs:
            if s.description == description:
                sub_ref = getattr(s, "ref", None)
                break
        log(f"Discovered sub_ref: {sub_ref}")

    start_t = time.time()
    last_sub_status = None
    
    while time.time() - start_t < timeout_min * 60:
        time.sleep(20)
        try:
            subs = api.competition_submissions(COMPETITION)
            for s in subs:
                ref = getattr(s, "ref", None)
                if (sub_ref and ref == sub_ref) or (s.description == description and time.time() - start_t < 180):
                    sub_ref = ref
                    status_str = str(getattr(s, "status", ""))
                    score = getattr(s, "public_score", None)
                    elapsed = int(time.time() - start_t)
                    
                    if status_str != last_sub_status or score is not None:
                        last_sub_status = status_str
                        log(f"Submission Ref {ref} status: {status_str} | Public Score: {score} (+{elapsed // 60}m{elapsed % 60}s)")
                        
                    has_score = (score is not None and str(score).strip() != "" and str(score).strip().lower() != "none")
                    if has_score:
                        log(f"\n=======================================================")
                        log(f"  OFFICIAL PUBLIC SCORE: {score}")
                        log(f"  Description: {description}")
                        log(f"  Ref: {ref}")
                        log(f"=======================================================\n")
                        return {"ref": ref, "score": score, "status": "SCORED"}
                    elif any(e in status_str.upper() for e in ["ERROR", "FAILED", "CANCELLED"]):
                        log(f"[!] Submission {ref} failed: {status_str}")
                        return {"ref": ref, "score": None, "status": status_str}
                    break
        except Exception as e:
            log(f"[!] Warning polling submissions: {e}")
            
    log(f"[!] Submission timed out waiting for score.")
    return {"ref": sub_ref, "score": None, "status": "TIMEOUT"}


def main():
    api = KaggleApi()
    api.authenticate()
    
    results = {}
    
    # --- PHASE 1: Wait for v43 kernel and submit ---
    log("=== PHASE 1: casmi26-v43-neural015 ===")
    v43_info = KERNELS["v43"]
    v43_ok = wait_for_kernel(api, v43_info["slug"], timeout_min=45)
    if not v43_ok:
        log("[!] v43 kernel failed. Halting before v43 submission.")
        return
        
    v43_res = submit_and_track_score(api, v43_info["slug"], v43_info["version"], v43_info["description"])
    results["v43"] = v43_res
    log(f"v43 Complete! Score: {v43_res.get('score')}")
    
    # --- PHASE 2: Wait for v44 kernel and submit ---
    log("\n=== PHASE 2: casmi26-v44-neural035 ===")
    v44_info = KERNELS["v44"]
    v44_ok = wait_for_kernel(api, v44_info["slug"], timeout_min=45)
    if not v44_ok:
        log("[!] v44 kernel failed. Halting before v44 submission.")
        return
        
    v44_res = submit_and_track_score(api, v44_info["slug"], v44_info["version"], v44_info["description"])
    results["v44"] = v44_res
    log(f"v44 Complete! Score: {v44_res.get('score')}")
    
    # Save final results
    out_file = AUDIT_DIR / "v43_v44_final_scores.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    log(f"All runs completed. Results recorded to {out_file}")


if __name__ == "__main__":
    main()
