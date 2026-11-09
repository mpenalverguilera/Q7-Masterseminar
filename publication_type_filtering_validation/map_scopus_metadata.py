#!/usr/bin/env python3
"""
map_scopus_metadata.py

Rebuilds raw_exports/scopus_26-11-25_metadata_updated_09-11-26.csv: the 98 records of the
original Scopus export (extraction-26-11-25/scopus.csv: title, DOI, link, abstract only) with
the full metadata of the current Scopus export (non_filtered_search/scopus_export_*.csv),
in the current export's column naming and order.

Matching per original row (original order kept):
  1. DOI key (clean_data.normalize_doi; null via doi_null_mask)
  2. standardised title (update_population.norm_title) when the DOI is null or not found
Every match is checked against the EID in the original Link.
Rows still unmatched are taken from MANUAL (rows exported by hand), matched by EID.

Usage (from the repo root):
  python publication_type_filtering_validation/map_scopus_metadata.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_preprocessing"))
from update_population import doi_keys, norm_title, txt  # noqa: E402

ORIG = ROOT / "data_preprocessing" / "data" / "raw" / "extraction-26-11-25" / "scopus.csv"
NEW = sorted((HERE / "non_filtered_search").glob("scopus_export_*.csv"))
MANUAL = [HERE / "ieee_jp_row.csv"]
OUT = ROOT / "raw_exports" / "scopus_26-11-25_metadata_updated_09-11-26.csv"


def read(p):
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def main():
    if len(NEW) != 1:
        sys.exit(f"expected exactly one scopus_export_*.csv in non_filtered_search, found {len(NEW)}")
    o, n = read(ORIG), read(NEW[0])
    cols = list(n.columns)
    o_eid = o["Link"].str.extract(r"eid=([^&]+)")[0]
    od, ot = doi_keys(o["DOI"]).values, [norm_title(t) for t in o["Document Title"]]
    by_doi, by_title = {}, {}
    for i, (d, t) in enumerate(zip(doi_keys(n["DOI"]).values, n["Title"].map(norm_title))):
        if d:
            by_doi.setdefault(d, i)
        by_title.setdefault(t, i)
    manual = pd.concat([read(p) for p in MANUAL if p.exists()], ignore_index=True) if MANUAL else pd.DataFrame()
    man_by_eid = {e: i for i, e in enumerate(manual.get("EID", []))}

    rows, how = [], []
    for k in range(len(o)):
        i, h = (by_doi.get(od[k]), "doi") if od[k] else (None, "")
        if i is None:
            i, h = by_title.get(ot[k]), "title"
        if i is not None:
            if n.at[i, "EID"] != o_eid[k]:
                sys.exit(f"EID mismatch for row {k}: {o_eid[k]} vs {n.at[i, 'EID']}")
            rows.append(n.loc[i, cols].to_dict())
        elif o_eid[k] in man_by_eid:
            m = manual.iloc[man_by_eid[o_eid[k]]]
            rows.append({c: txt(m.get(c, "")) for c in cols})
            h = "manual"
        else:
            r = {c: "" for c in cols}
            r.update(Title=o.at[k, "Document Title"], DOI=o.at[k, "DOI"], Link=o.at[k, "Link"],
                     Abstract=o.at[k, "Abstract"], Source="Scopus", EID=o_eid[k])
            rows.append(r)
            h = "UNMATCHED"
        how.append(h)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(OUT, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)
    out = read(OUT)
    print(f"original: {ORIG.name} ({len(o)} rows) | current export: {NEW[0].name} ({len(n)} rows)")
    print(f"written: {OUT} ({len(out)} rows, {len(cols)} columns)")
    print("matched by:", pd.Series(how).value_counts().to_dict(), "| all EIDs verified")
    print("document types:", out["Document Type"].value_counts().to_dict())
    print("rows with DOI:", int((out["DOI"] != "").sum()), f"(original {int((o['DOI'] != '').sum())})",
          "| rows with abstract:", int((out["Abstract"] != "").sum()))
    for k, h in enumerate(how):
        if h in ("manual", "UNMATCHED"):
            print(f"  {h}: {o.at[k, 'Document Title'][:80]}")


if __name__ == "__main__":
    main()
