"""Monitor v40 and v41 kernels, download outputs upon completion, and perform full verification audit."""
import json
import os
import sys
import time
import hashlib
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNELS = {
    "v40": "ravisinghiitbhu/casmi26-v40-candidate-evidence-fix",
    "v41": "ravisinghiitbhu/casmi26-v41-neural025-reproduction"
}

BASE_DIR = Path("audits/2026-10-25-recovery")
BASE_DIR.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

print("Starting monitor for v40 and v41...", flush=True)

finished = {}

while len(finished) < len(KERNELS):
    for name, slug in KERNELS.items():
        if name in finished:
            continue
        try:
            status_obj = api.kernels_status(slug)
            status_str = getattr(status_obj, "status", str(status_obj))
            status_name = getattr(status_str, "name", str(status_str)).rsplit(".", 1)[-1]
            print(f"[{time.strftime('%H:%M:%S')}] {name} ({slug}): {status_name}", flush=True)
            
            if status_name == "COMPLETE":
                print(f"[+] {name} COMPLETE! Downloading output...", flush=True)
                out_dir = BASE_DIR / f"{name}_download"
                out_dir.mkdir(parents=True, exist_ok=True)
                api.kernels_output(f"{slug}/1", str(out_dir), quiet=True)
                
                # Audit the output
                files = list(out_dir.glob("*"))
                print(f"[+] {name} downloaded {len(files)} files into {out_dir}:", flush=True)
                for f in sorted(files):
                    print(f"    - {f.name} ({f.stat().st_size:,} bytes)", flush=True)
                
                audit = {"name": name, "slug": slug, "status": "COMPLETE", "files": {}}
                for f in files:
                    if f.is_file():
                        h = hashlib.sha256(f.read_bytes()).hexdigest()
                        audit["files"][f.name] = {"size": f.stat().st_size, "sha256": h}
                        
                # Specific verification
                sub_csv = out_dir / "submission.csv"
                if sub_csv.exists():
                    lines = sub_csv.read_text().splitlines()
                    audit["submission_rows"] = len(lines) - 1
                    cco_count = sum(1 for line in lines[1:] if line.endswith(",CCO"))
                    audit["cco_count"] = cco_count
                    print(f"[+] {name} submission.csv rows: {len(lines)-1}, CCO placeholder count: {cco_count}", flush=True)
                
                for receipt_name in ["v40_recovery_receipt.json", "e004_verification.json", "rank2_overlay.json", "submission_neural.log"]:
                    rec_path = out_dir / receipt_name
                    if rec_path.exists():
                        print(f"[+] {name} found {receipt_name}:", flush=True)
                        content = rec_path.read_text()
                        print(content[:1500], flush=True)
                        if receipt_name.endswith(".json"):
                            try:
                                audit[receipt_name] = json.loads(content)
                            except Exception:
                                pass
                
                finished[name] = audit
                
            elif status_name in {"ERROR", "FAILED", "CANCELLED"}:
                print(f"[!] {name} FAILED with status: {status_name}", flush=True)
                finished[name] = {"name": name, "slug": slug, "status": status_name}
        except Exception as e:
            print(f"[!] Polling warning for {name}: {e}", flush=True)
            
    if len(finished) < len(KERNELS):
        time.sleep(20)

# Save combined audit
summary_path = BASE_DIR / "v40_v41_completion_audit.json"
summary_path.write_text(json.dumps(finished, indent=2) + "\n")
print(f"[+] All monitored kernels finished. Audit written to {summary_path}", flush=True)
