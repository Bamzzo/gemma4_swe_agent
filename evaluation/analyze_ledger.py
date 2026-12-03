"""Reproduce the headline figures from evaluation/ledger.csv. Stdlib only."""

from __future__ import annotations

import csv
from pathlib import Path


def main() -> None:
    path = Path(__file__).resolve().parents[1] / "evaluation" / "ledger.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    scored = [row for row in rows if row["status"] == "scored"]
    timeouts = [row for row in rows if row["status"] == "timeout"]
    best = max(scored, key=lambda row: float(row["private_score"]))
    v7_public = [row["public_score"] for row in rows if row["version"] == "v7"]
    v21 = next(row for row in rows if row["version"] == "v21")
    print(f"submissions {len(rows)}")
    print(f"scored {len(scored)}")
    print(f"timeout {len(timeouts)}")
    print(f"best_private {best['version']} {best['private_score']}")
    print("v7_public " + " ".join(v7_public))
    print(f"v21_public {v21['public_score']}")
    print(f"v21_private {v21['private_score']}")
    print("final_private_rank 1285/7238")
    print("final_private_score 0.15")
    expected = (
        len(rows) == 24
        and len(scored) == 22
        and len(timeouts) == 2
        and best["version"] == "v15"
        and best["private_score"] == "0.18"
        and v7_public == ["0.18", "0.15", "0.13"]
        and v21["public_score"] == "0.05"
        and v21["private_score"] == "0.03"
    )
    if not expected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
