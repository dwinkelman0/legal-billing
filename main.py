"""Classify billing narratives into task codes (single entrypoint)."""

import argparse
import os
from pathlib import Path

import polars

from classify import BATCH_SIZE, DEFAULT_MODEL, classify_frame

THIS_PATH = Path(__file__)

DEFAULT_INPUT = THIS_PATH.parent / "data" / "sample.csv"
DEFAULT_OUTPUT = THIS_PATH.parent / "data" / "classified.csv"


def load_input(path: str) -> polars.DataFrame:
    df = polars.read_csv(path)
    if "date" in df.columns:
        df = df.with_columns(polars.col("date").str.to_date("%Y/%m/%d", strict=False))
    else:
        return df
    return df


def run() -> None:
    """CLI entrypoint: classify a billing CSV."""
    parser = argparse.ArgumentParser(description="Classify billing records.")
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("output", nargs="?", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    df = load_input(args.input)
    classified = classify_frame(df, args.model, batch_size=args.batch_size)
    classified.write_csv(args.output)

    poor = classified.filter(polars.col("needs_review"))
    total = classified.height
    print(f"Total: {total}, Well: {total - poor.height}, Poor: {poor.height}")
    print(poor.select(["biller", "narrative", "suggested_code", "confidence"]))
    out = Path(args.output)
    review_path = str(out.with_name(f"{out.stem}_review{out.suffix or '.csv'}"))
    poor.write_csv(review_path)
    print(f"Review queue written to: {review_path}")


if __name__ == "__main__":
    run()
