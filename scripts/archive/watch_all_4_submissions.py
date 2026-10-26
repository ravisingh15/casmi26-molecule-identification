"""Monitor all 4 active competition submissions until they complete and score."""
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
REFS = [57527164, 57527167, 57527809, 57528003]

api = KaggleApi()
api.authenticate()

print(f"Monitoring 4 active competition submissions: {REFS}...")

while REFS:
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.ref in REFS:
                stat_str = str(s.status).replace("SubmissionStatus.", "")
                score_str = str(s.public_score) if s.public_score else "PENDING"
                desc = s.description[:45] if s.description else ""
                print(f"[{time.strftime('%H:%M:%S')}] Ref {s.ref} | Status: {stat_str} | Score: {score_str} | {desc}")
                if stat_str in ["COMPLETE", "ERROR", "FAILED"]:
                    print(f"\n*** SUBMISSION {s.ref} FINISHED! Score: {score_str} | Desc: {s.description} ***\n")
                    REFS.remove(s.ref)
    except Exception as e:
        print(f"Notice: {e}")
    time.sleep(60)

print("All submissions evaluated!")
