from pathlib import Path

import polars

THIS_PATH = Path(__file__)

SAMPLE_CSV = THIS_PATH.parent / "data" / "sample.csv"


BILLING_CODES = [""]


def main():
    df = polars.read_csv(SAMPLE_CSV).with_columns(
        polars.col("date").str.to_date("%Y/%m/%d", strict=False)
    )
    print(df)


if __name__ == "__main__":
    main()
