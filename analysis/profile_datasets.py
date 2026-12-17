"""Profile a downloaded dataset: shape, columns, label counts and sample rows.

Usage:
  uv run python -I analysis/profile_datasets.py <dataset_dir> [--glob PATTERN]
      [--filter COL=VALUE ...] [--n 8] [--maxlen 300] [--seed 0] [--no-header]

Prints to the terminal only. Counts may be copied into docs/dataset-review.md.
Row text may not, except one short, non-harmful quote per dataset.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

READERS = {
    ".parquet": lambda p, header: pd.read_parquet(p),
    ".csv": lambda p, header: pd.read_csv(p, header=header, encoding_errors="replace"),
    ".tsv": lambda p, header: pd.read_csv(p, sep="\t", header=header, encoding_errors="replace"),
    ".jsonl": lambda p, header: pd.read_json(p, lines=True),
}


def read_json(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return pd.DataFrame(v)
        return pd.DataFrame([data])
    return pd.DataFrame(data)


def load(path, header="infer"):
    if path.suffix == ".json":
        return read_json(path)
    return READERS[path.suffix](path, header)


def describe(df, max_levels=40):
    print(f"  rows={len(df)} cols={len(df.columns)}")
    for col in df.columns:
        s = df[col]
        try:
            nun = s.nunique(dropna=False)
        except TypeError:  # unhashable values (lists, dicts)
            print(f"  - {col}: non-scalar, e.g. {str(s.iloc[0])[:120]!r}")
            continue
        is_text = pd.api.types.is_string_dtype(s) or s.dtype == object
        if nun <= max_levels:
            # Count on full values; truncate only for display, so similar labels never merge.
            counts = [(str(k)[:60], int(v)) for k, v in s.value_counts(dropna=False).items()]
            print(f"  - {col} ({nun} levels): {counts}")
        elif is_text:
            lens = s.astype(str).str.len()
            print(f"  - {col}: text, {nun} unique, median len {int(lens.median())}")
        else:
            print(f"  - {col}: {s.dtype}, {nun} unique, range {s.min()}..{s.max()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--glob", default="**/*")
    ap.add_argument("--filter", action="append", default=[])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-describe", action="store_true")
    ap.add_argument("--no-header", action="store_true", help="CSV/TSV files have no header row (e.g. XSafety)")
    args = ap.parse_args()
    header = None if args.no_header else "infer"

    files = sorted(
        p
        for p in Path(args.root).glob(args.glob)
        if p.is_file() and (p.suffix in READERS or p.suffix == ".json") and p.name != "_source.json" and ".cache" not in p.parts
    )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", args.maxlen)
    for path in files:
        print(f"\n=== {path.relative_to(args.root)}")
        try:
            df = load(path, header)
        except Exception as e:
            print(f"  could not read: {type(e).__name__}: {str(e)[:200]}")
            continue
        missing = [f.split("=", 1)[0] for f in args.filter if f.split("=", 1)[0] not in df.columns]
        if missing:
            print(f"  skipped: filter column(s) {missing} not in this file")
            continue
        for f in args.filter:
            col, val = f.split("=", 1)
            df = df[df[col].astype(str) == val]
        if not args.no_describe:
            describe(df)
        if args.n and len(df):
            sample = df.sample(min(args.n, len(df)), random_state=args.seed)
            for _, row in sample.iterrows():
                cells = {k: (str(v)[: args.maxlen]) for k, v in row.items()}
                print("  >", cells)


if __name__ == "__main__":
    main()
