"""SUBMISSION BLOCKED: CASMI26 Apex v900 contains verified regressions (-0.022 LB).
Do not submit. See audits/2026-10-21-regression/postmortem.json.
"""
import sys

print("BLOCKED: CASMI26 Apex v900 is blocked from competition submission.", file=sys.stderr)
print("Reason: Combines uncalibrated DreamsFP D2 (-0.007) and universal MetFrag-Lite (-0.015).", file=sys.stderr)
print("See audits/2026-10-21-regression/postmortem.json", file=sys.stderr)
sys.exit(1)
