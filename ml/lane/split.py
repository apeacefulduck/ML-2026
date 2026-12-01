"""Create deterministic session-grouped train/val/test splits for lane tracking.

Reads data/lane/annotations/etiketler.csv, keeps rows with status == 'ok',
and assigns entire sessions to train, val, or test to prevent frame leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

CSV_FIELDS = ["image_path", "session_id", "x", "y", "width", "height", "status"]


VALID_STATUSES = {"ok", "no_target"}


def load_usable_rows_by_session(csv_path: Path) -> Dict[str, List[dict]]:
    """Load usable ('ok' and 'no_target') annotation rows grouped by session_id.

    Rows marked 'skip' are excluded and never auto-converted to 'no_target'.
    """
    grouped: Dict[str, List[dict]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] in VALID_STATUSES:
                grouped[row["session_id"]].append(row)
    return dict(grouped)


def assign_sessions(
    grouped: Dict[str, List[dict]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Assign sessions to train/val/test by greedily matching target sample counts."""
    sessions = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(sessions)

    total = sum(len(grouped[s]) for s in sessions)
    target_val = total * val_ratio
    target_test = total * test_ratio

    val_sessions: List[str] = []
    test_sessions: List[str] = []
    train_sessions: List[str] = []

    val_count = 0
    test_count = 0

    for sess in sessions:
        n = len(grouped[sess])
        need_val = target_val - val_count
        need_test = target_test - test_count

        if need_test > 0 and (need_test >= need_val or len(test_sessions) == 0) and (
            test_count + n <= target_test * 1.4 or len(test_sessions) == 0
        ):
            test_sessions.append(sess)
            test_count += n
        elif need_val > 0 and (val_count + n <= target_val * 1.4 or len(val_sessions) == 0):
            val_sessions.append(sess)
            val_count += n
        else:
            train_sessions.append(sess)

    return sorted(train_sessions), sorted(val_sessions), sorted(test_sessions)


def write_split_csv(out_path: Path, session_ids: List[str], grouped: Dict[str, List[dict]]) -> int:
    """Write rows for the given sessions to out_path and return row count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    for sess in session_ids:
        rows.extend(grouped[sess])

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Oturum bazli grouped train/val/test bolme.")
    parser.add_argument("--track-version", type=str, default=None, help="Pist surumu (orn: track_v2).")
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.input_csv is None:
        args.input_csv = (
            Path("data/lane") / args.track_version / "annotations" / "etiketler.csv"
            if args.track_version
            else Path("data/lane/annotations/etiketler.csv")
        )
    if args.out_dir is None:
        args.out_dir = Path("data/lane") / args.track_version / "splits" if args.track_version else Path("data/lane/splits")

    grouped = load_usable_rows_by_session(args.input_csv)
    if len(grouped) < 3:
        raise ValueError(f"En az 3 oturum gerekli, bulunan: {len(grouped)}")

    train_s, val_s, test_s = assign_sessions(grouped, args.val_ratio, args.test_ratio, args.seed)
    n_train = write_split_csv(args.out_dir / "train.csv", train_s, grouped)
    n_val = write_split_csv(args.out_dir / "val.csv", val_s, grouped)
    n_test = write_split_csv(args.out_dir / "test.csv", test_s, grouped)
    total = n_train + n_val + n_test

    def split_info(sess_list: List[str], n_samples: int) -> dict:
        n_ok = sum(1 for s in sess_list for r in grouped[s] if r["status"] == "ok")
        n_nt = sum(1 for s in sess_list for r in grouped[s] if r["status"] == "no_target")
        return {
            "sessions": sess_list,
            "session_count": len(sess_list),
            "samples": n_samples,
            "ok": n_ok,
            "no_target": n_nt,
            "ratio": round(n_samples / total, 4),
        }

    total_ok = sum(1 for sess in (train_s + val_s + test_s) for r in grouped[sess] if r["status"] == "ok")
    total_no_target = sum(1 for sess in (train_s + val_s + test_s) for r in grouped[sess] if r["status"] == "no_target")

    summary = {
        "track_version": args.track_version,
        "seed": args.seed,
        "total_samples": total,
        "total_ok": total_ok,
        "total_no_target": total_no_target,
        "splits": {
            "train": split_info(train_s, n_train),
            "val": split_info(val_s, n_val),
            "test": split_info(test_s, n_test),
        },
    }
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
