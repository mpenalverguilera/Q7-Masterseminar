"""Return a reproducible random subset of the records to screen in a population CSV.

Only rows with an empty 'reason' column are drawn (rows marked 'Excluded - Duplicated DOI' /
'Excluded - Duplicated title' by update_population.py are never sampled). The CSV must have
a 'reason' column.

Usage:
    python random_subset.py [CSV_PATH] [-n 50] [--seed 42] [-o OUTPUT]

Edit CSV_PATH below (or pass a path on the command line) to configure the input.
"""
import argparse
from pathlib import Path

import pandas as pd

# --- Configuration -----------------------------------------------------------
CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "data_preprocessing/data/clean/extraction_15-11-26/population_b.csv"
)
N = 50
SEED = 42
# -----------------------------------------------------------------------------


def to_screen(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that need screening: empty 'reason'."""
    if "reason" not in df.columns:
        raise SystemExit("No 'reason' column: run update_population.py first (it marks the duplicates).")
    return df[df["reason"].fillna("").str.strip() == ""]


def random_subset(csv_path: Path, n: int = N, seed: int = SEED) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    pool = to_screen(df)
    print(f"{csv_path.name}: {len(df)} rows, {len(pool)} to screen, {len(df) - len(pool)} excluded")
    return pool.sample(n=min(n, len(pool)), random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", default=CSV_PATH, type=Path)
    parser.add_argument("-n", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output CSV (default: <input>_subset_n<N>_seed<SEED>.csv next to this script)")
    args = parser.parse_args()

    subset = random_subset(args.csv_path, args.n, args.seed)
    out = args.output or Path(__file__).resolve().parent / (
        f"{args.csv_path.stem}_subset_n{args.n}_seed{args.seed}.csv"
    )
    subset.to_csv(out, index=False)
    print(f"Wrote {len(subset)} rows to {out}")


if __name__ == "__main__":
    main()
