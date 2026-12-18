"""Exit 0 if this project's OpenRouter spend is under the cap, else exit 1.

Spend is measured from the account's usage when the project started: set OPENROUTER_BASELINE_USAGE in
.env to the account's total usage before the first run (the first line this script prints shows it).
Usage: budget.py [cap_usd]   (default 9.0)
"""
import json
import os
import sys
import urllib.request

from common import ANALYSIS  # noqa: F401  (loads .env)

BASELINE_USAGE = float(os.environ.get("OPENROUTER_BASELINE_USAGE", 0))

cap = float(sys.argv[1]) if len(sys.argv) > 1 else 9.0
req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
                             headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
d = json.load(urllib.request.urlopen(req))["data"]
spent = d["total_usage"] - BASELINE_USAGE
print(f"project spend ${spent:.2f} of cap ${cap:.2f}; account total usage ${d['total_usage']:.4f}; "
      f"balance ${d['total_credits'] - d['total_usage']:.2f}")
sys.exit(0 if spent < cap else 1)
