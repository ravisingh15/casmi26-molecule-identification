"""SUBMISSION BLOCKED: CASMI26 Apex v800 contains verified regressions (0.432 LB).
Do not submit. See audits/2026-10-21-regression/postmortem.json.
"""
import sys

print("BLOCKED: CASMI26 Apex v800 is blocked from competition submission.", file=sys.stderr)
print("Reason: Universal MetFrag-Lite forced across GLACIER molecules (-0.015).", file=sys.stderr)
print("See audits/2026-10-21-regression/postmortem.json", file=sys.stderr)
sys.exit(1)
