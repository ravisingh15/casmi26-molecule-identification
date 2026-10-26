"""Watch the GPU representation experiment kernel and pull its results upon completion."""
import time, subprocess
from pathlib import Path

KERNEL_SLUG = "ravisinghiitbhu/casmi26-representation-unfamiliar-gpu"
OUT_DIR = Path("experiments/kaggle_gpu_representation_benchmark/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Monitoring {KERNEL_SLUG}...")
start_time = time.time()

while True:
    try:
        proc = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True, check=True)
        status_line = proc.stdout.strip()
        elapsed = int(time.time() - start_time)
        print(f"[{time.strftime('%H:%M:%S')}] {status_line} | Elapsed: {elapsed//60}m {elapsed%60}s")
        
        if "COMPLETE" in status_line:
            print("Kernel execution completed successfully! Downloading outputs...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)], check=True)
            print(f"Outputs saved to {OUT_DIR}")
            res_file = OUT_DIR / "REPRESENTATION_EXPERIMENT_RESULTS.json"
            if res_file.exists():
                print("Results JSON loaded:")
                print(res_file.read_text())
            break
        elif any(err in status_line for err in ["ERROR", "FAILED", "CANCELLED"]):
            print(f"Kernel terminated with error: {status_line}")
            logs = subprocess.run(["kaggle", "kernels", "logs", KERNEL_SLUG], capture_output=True, text=True)
            print("Last 40 lines of logs:")
            print("\n".join(logs.stdout.splitlines()[-40:]))
            break
    except Exception as e:
        print(f"Warning: {e}")
    
    time.sleep(30)
