"""Summarize an AlexNet ratio sweep and flag CA-preserving defense candidates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_rows(run_root: Path) -> list[dict]:
    rows = []
    for path in sorted(run_root.glob("*/results.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "success" and row.get("model") == "alexnet":
            rows.append(row)
    if not rows:
        raise ValueError(f"no successful AlexNet results under {run_root}")
    return rows


def summarize(rows: list[dict], max_ca_drop_pp: float) -> list[dict]:
    baselines = {
        (row.get("bit_width"), row["processing_order"]): row["clean_accuracy"]
        for row in rows
        if row["processing_order"] in {"FP32", "Q"}
    }
    fp32 = next(row["clean_accuracy"] for row in rows if row["processing_order"] == "FP32")
    result = []
    for row in rows:
        order = row["processing_order"]
        bits = row.get("bit_width")
        baseline = fp32 if bits is None else baselines[(bits, "Q")]
        ca_drop_pp = 100.0 * (baseline - row["clean_accuracy"])
        result.append({
            "run_id": row["run_id"],
            "order": order,
            "bits": bits,
            "method": row.get("pruning_method"),
            "ratio": row.get("target_ratio"),
            "clean_accuracy_pct": 100.0 * row["clean_accuracy"],
            "ca_drop_vs_matching_baseline_pp": ca_drop_pp,
            "asr_all_pct": 100.0 * row["asr_all"],
            "asr_non_target_pct": 100.0 * row["asr_non_target"],
            "ca_preserved": ca_drop_pp <= max_ca_drop_pp,
        })
    return sorted(
        result,
        key=lambda row: (
            not row["ca_preserved"],
            row["asr_non_target_pct"],
            row["ca_drop_vs_matching_baseline_pp"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/analysis/alexnet/ratio_sweep"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/alexnet/report/data/ratio_sweep_summary.csv"),
    )
    parser.add_argument("--max-ca-drop-pp", type=float, default=2.0)
    args = parser.parse_args()
    rows = summarize(load_rows(args.runs), args.max_ca_drop_pp)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
