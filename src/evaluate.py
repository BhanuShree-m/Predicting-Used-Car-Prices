"""Recreate diagnostic tables and plots from training outputs."""
from pathlib import Path
import json
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def main():
    path = ROOT / "reports" / "tables" / "final_test_metrics.json"
    if not path.exists():
        raise FileNotFoundError("Run `python -m src.train` first.")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    print(pd.DataFrame([metrics]).to_string(index=False))

if __name__ == "__main__":
    main()
