"""Monitor v42 kernel execution, download outputs upon completion, and verify stage health."""
import json
import os
import sys
import time
import subprocess
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL_SLUG = "ravisinghiitbhu/casmi26-v42-physics-isomer-disambiguation"
OUT_DIR = Path("audits/2026-10-25-recovery/v42_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

print(f"Monitoring kernel: {KERNEL_SLUG}...", flush=True)
start_t = time.time()

while True:
    try:
        status_obj = api.kernels_status(KERNEL_SLUG)
        status_str = getattr(status_obj, "status", str(status_obj))
        status_name = getattr(status_str, "name", str(status_str)).rsplit(".", 1)[-1]
        elapsed = int(time.time() - start_t)
        print(f"[{time.strftime('%H:%M:%S')} - {elapsed//60}m{elapsed%60}s] Status: {status_name}", flush=True)

        if status_name == "COMPLETE":
            print("[+] Kernel execution completed! Downloading outputs...", flush=True)
            subprocess.run([
                "kaggle", "kernels", "output", KERNEL_SLUG,
                "-p", str(OUT_DIR),
                "--file-pattern", ".*\\.(csv|json|log)",
                "--page-size", "200"
            ], check=True)

            print("[+] Download completed. Performing verification...", flush=True)
            files = list(OUT_DIR.glob("*"))
            for f in sorted(files):
                print(f"  - {f.name} ({f.stat().st_size:,} bytes)", flush=True)

            for rec in ["v42_isomer_report.json", "v42_isomer_audit.json", "v43_execution_receipt.json"]:
                p = OUT_DIR / rec
                if p.exists():
                    print(f"\n--- {rec} ---")
                    print(p.read_text()[:1200], flush=True)
            break
        elif status_name in {"ERROR", "FAILED", "CANCELLED"}:
            print(f"[!] Kernel failed with status: {status_name}", flush=True)
            break
    except Exception as e:
        print(f"[!] Warning during polling: {e}", flush=True)

    time.sleep(30)
