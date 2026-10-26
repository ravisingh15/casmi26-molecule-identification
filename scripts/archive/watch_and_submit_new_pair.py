"""Monitor running GPU jobs (v26, v24) and submissions (v25, v23)."""
import time, subprocess
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

KERNELS = {
    "ravisinghiitbhu/casmi26-v26-n1-fivefold-unq": {
        "desc": "CASMI26 v26 N1 FiveFold UNQ (5-Fold FPNet Ensemble + LOTUS Knowledge Prior + UNQ Rank-1 Uniqueness)",
        "submitted": False
    },
    "ravisinghiitbhu/casmi26-v24-upstream-v16": {
        "desc": "CASMI26 v24 Upstream V16 (Clean Public 0.464 Reproducer | 1-Fold + 6 Analogue Parents)",
        "submitted": False
    }
}

SUBMISSIONS_TO_TRACK = [57527164, 57527167]

api = KaggleApi()
api.authenticate()

print("Watcher daemon active for GPU kernels and competition scoring...")

while True:
    try:
        # 1. Track competition submissions
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref in SUBMISSIONS_TO_TRACK:
                status_str = str(s.status).replace("SubmissionStatus.", "")
                score_str = str(s.public_score) if s.public_score else "PENDING"
                print(f"[{time.strftime('%H:%M:%S')}] Sub {s.ref} | Status: {status_str} | Score: {score_str} | {s.description[:40]}...")
                if status_str == "COMPLETE":
                    SUBMISSIONS_TO_TRACK.remove(s.ref)

        # 2. Track running GPU kernels and auto-submit
        for slug, meta in KERNELS.items():
            if not meta["submitted"]:
                res = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True)
                stat_line = res.stdout.strip().replace("KernelWorkerStatus.", "")
                print(f"[{time.strftime('%H:%M:%S')}] Kernel {slug.split('/')[-1]}: {stat_line}")
                
                if "COMPLETE" in stat_line:
                    print(f"Submitting {slug} to competition via competition_submit_code...")
                    receipt = api.competition_submit_code(
                        "submission.csv",
                        meta["desc"],
                        competition=COMPETITION,
                        kernel=slug,
                        kernel_version=1
                    )
                    print(f"Submitted successfully! {receipt}")
                    meta["submitted"] = True
                    SUBMISSIONS_TO_TRACK.append(receipt.get("ref"))

        if not SUBMISSIONS_TO_TRACK and all(m["submitted"] for m in KERNELS.values()):
            print("All tasks and submissions finished!")
            break

    except Exception as e:
        print(f"Watcher loop notice: {e}")

    time.sleep(60)
