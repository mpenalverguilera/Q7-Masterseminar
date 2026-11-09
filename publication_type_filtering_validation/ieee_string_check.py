#!/usr/bin/env python3
"""
ieee_string_check.py

Checks whether the records of an IEEE Xplore CSV export satisfy the original
population A search string in their ABSTRACT, which is the only field the
original string searches (Table 1 of the paper):

  ("Abstract": "autonomous agent" OR "software agent" OR "multi-agent" OR "bot"
   OR "agentic" OR "robotic")
  AND ("Abstract": "plan*")
  AND ("Abstract": "architecture" OR "hybrid" OR "cognitive" OR "neuro-symbolic"
   OR "neurosymbolic" OR "BDI" OR "belief desire intention")

Matching is case-insensitive, treats hyphens and punctuation as spaces and
accepts plurals. On the original export of 26 Nov 2025 (iee.csv) it matches
696 of 696 records, so any non-matching record in an update export was returned
by a wider query than the original one.

Usage:
  python ieee_string_check.py export1.csv [export2.csv ...]
Writes <export>_not_matching.csv next to each input.
"""
import re
import sys
from pathlib import Path

import pandas as pd


def norm(text):
    return " " + re.sub(r"[^a-z0-9]+", " ", str(text).lower()) + " "


def phrase(a, *terms):
    return any(f" {t} " in a or f" {t}s " in a for t in terms)


def block1(a):
    return phrase(a, "autonomous agent", "software agent", "multi agent", "multiagent",
                  "bot", "agentic", "robotic")


def block2(a):
    return re.search(r" plan[a-z]* ", a) is not None


def block3(a):
    return phrase(a, "architecture", "hybrid", "cognitive", "neuro symbolic", "neurosymbolic",
                  "bdi", "belief desire intention")


def matches(abstract):
    a = norm(abstract)
    return block1(a) and block2(a) and block3(a)


def main(paths):
    for p in map(Path, paths):
        df = pd.read_csv(p, low_memory=False)
        ok = df["Abstract"].fillna("").map(matches)
        print(f"{p.name}: {len(df)} records, {int(ok.sum())} match the original string "
              f"in the abstract, {int((~ok).sum())} do not")
        if (~ok).any():
            out = p.with_name(p.stem + "_not_matching.csv")
            cols = [c for c in ("Document Title", "DOI", "Publication Year", "Date Added To Xplore",
                                "Publication Title") if c in df.columns]
            df.loc[~ok, cols].to_csv(out, index=False)
            print(f"  list written to {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
