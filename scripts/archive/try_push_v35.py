"""Retry pushing v35 until Kaggle completes GPU session teardown and accepts it."""
import subprocess, time, sys

print("[+] Waiting for Kaggle GPU slot 2 deallocation...")
for attempt in range(1, 120):
    res = subprocess.run(["kaggle", "kernels", "push", "-p", "archive/kaggle_runs/kaggle_submission_v35_optimal_prior"], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    print(f"[{time.strftime('%H:%M:%S')}] Attempt {attempt}: {out[:120]}")
    if "successfully pushed" in out.lower():
        print(f"\n[+] SUCCESS! v35 successfully launched onto Kaggle GPU Slot 2!")
        print(f"[+] Launching watcher watch_v35_and_submit.py...")
        subprocess.run(["python3", "watch_v35_and_submit.py"])
        sys.exit(0)
    elif "Maximum batch GPU session count" not in out:
        print(f"[!] Unexpected response: {out}")
    time.sleep(15)

print("[!] Timed out waiting for GPU session deallocation.")
sys.exit(1)
