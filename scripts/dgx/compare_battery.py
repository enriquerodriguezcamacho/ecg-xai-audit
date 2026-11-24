"""Exit 1 unless two battery output directories hold identical per-sample tables (interruption / resume check, D-035).

uv run python scripts/dgx/compare_battery.py <dir A> <dir B>
Compares every <check>.parquet present in A (rows sorted by check, method, strategy, step, ecg_id; exact values,
NaNs equal) and the verdicts; prints the first difference.
"""

import json
import sys
from pathlib import Path

import pandas as pd

KEYS = ("check", "method", "strategy", "step", "ecg_id", "other_run", "level", "class")


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in KEYS if k in df.columns]
    return df.sort_values(keys).reset_index(drop=True)[sorted(df.columns)]


def compare(a: Path, b: Path) -> list[str]:
    problems = []
    for pa in sorted(a.glob("*.parquet")):
        pb = b / pa.name
        if not pb.is_file():
            problems.append(f"{pa.name}: missing in {b}")
            continue
        try:
            pd.testing.assert_frame_equal(_norm(pd.read_parquet(pa)), _norm(pd.read_parquet(pb)), check_dtype=False)
        except AssertionError as e:
            problems.append(f"{pa.name}: {str(e).splitlines()[0]}")
    va = json.loads((a / "verdicts.json").read_text())["verdicts"]
    vb = json.loads((b / "verdicts.json").read_text())["verdicts"]
    if json.dumps(va, sort_keys=True, default=str) != json.dumps(vb, sort_keys=True, default=str):
        problems.append("verdicts differ")
    return problems


def main() -> None:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    problems = compare(a, b)
    for p in problems:
        print(f"[compare] DIFF {p}")
    n = len(list(a.glob("*.parquet")))
    print(f"[compare] {n} tables compared, {len(problems)} differences")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
