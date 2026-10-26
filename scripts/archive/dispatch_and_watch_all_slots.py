"""Master Autonomous Submissions Tracker for CASMI 2026.

Tracks all 4 active submissions submitted today:
- Slot 1: v28 (Ref 57567680) - Dual-Polarity Consensus + MIST
- Slot 2: v29 (Ref 57568282) - LooseGate SOTA + Calibrated Tri-Engine
- Slot 3: v30 (Ref 57569270) - Negative MetFrag-Lite Rescoring + LooseGate + MIST
- Slot 4: v31 (Ref 57569275) - Flagship Full Frontier with Tautomer-Safe Rank-1 Uniqueness
"""
import time, sys
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
REFS = {
    57567680: "v28 Dual-Polarity Consensus",
    57568282: "v29 Grand Consensus + LooseGate",
    57569270: "v30 MetFrag Negative-Mode",
    57569275: "v31 Flagship UNQ Meta-Ranker"
}

api = KaggleApi()
api.authenticate()

print("[+] All 4 submissions successfully deployed! Tracking scoring queue...", flush=True)

finished = {}

while True:
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref in REFS:
                stat = str(s.status)
                score = getattr(s, 'public_score', None)
                label = REFS[s.ref]
                
                if s.ref not in finished:
                    if stat in ['SubmissionStatus.COMPLETE', 'COMPLETE']:
                        finished[s.ref] = score
                        print(f"[{time.strftime('%H:%M:%S')}] *** {label} (Ref {s.ref}) COMPLETED! SCORE: {score} ***", flush=True)
                    elif any(k in stat for k in ['ERROR', 'FAILED']):
                        finished[s.ref] = 'ERROR'
                        print(f"[{time.strftime('%H:%M:%S')}] *** {label} (Ref {s.ref}) FAILED: {s.error_description} ***", flush=True)
                    else:
                        print(f"[{time.strftime('%H:%M:%S')}] {label} (Ref {s.ref}): {stat}...", flush=True)

        if len(finished) == len(REFS):
            print("\n[+] ALL 4 SUBMISSIONS HAVE BEEN EVALUATED!", flush=True)
            for r, lab in REFS.items():
                print(f"  - {lab}: {finished.get(r)}")
            sys.exit(0)

    except Exception as exc:
        print(f"Polling exception: {exc}", flush=True)

    time.sleep(30)
