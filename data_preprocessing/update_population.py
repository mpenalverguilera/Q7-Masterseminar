#!/usr/bin/env python3
"""
update_population.py

Update the SMS population with a new extraction folder.

Reading, DOI null handling, DOI normalisation and DOI sorting are imported from clean_data.py,
so the update is processed exactly like the original population:
  - .bib -> clean_data.convert_bib_to_csvs (bibtexparser v1, entry.get('doi')) -> *_bib_converted.csv
  - csv  -> clean_data.read_csv_flexible (pandas) + clean_data.map_and_select (DOI/Document title/Abstract)
  - null DOI = clean_data.doi_null_mask, DOI key = clean_data.normalize_doi,
    order = clean_data.sort_by_doi.

Inputs (data/raw/<folder>/):
  population_a_*  -> population A files (--a-prefix). Recommended names:
                       population_a_update_<db>_<year>.<ext>   update runs, one per year (_2025, _2026): year >= 2025
                       population_a_doctype_fix_<db>.<ext>     separate round, NO year in the name: not year-filtered
                                                               (its date range is set by the query)
  population_b_*  -> population B search (all years)
  (.csv from IEEE / Scopus / Semantic Scholar, .bib from ACM; <db> must contain ieee, scopus or acm)

Deduplication (dedup_population): one rule per population. Two rows are the same record when their DOI key
OR their normalised title (norm_title: lower case, letters and digits only) is equal. A missing DOI is not
an exclusion criterion: such rows are matched by title only. The first row of a record is kept, preferring
a published DOI over an arXiv DOI (10.48550/...) over no DOI; the others get reason
'Excluded - Duplicated DOI' or 'Excluded - Duplicated title' and duplicate_of = the kept record.
  A: rows that match the old population (DOI or title) are overlap: not re-added and not in
     population_a_update.csv (not a duplicate removal); the rest are deduplicated within A.
  B: deduplicated within B only. Rows also in the old population or A are kept and flagged in also_in,
     because B is screened against the B criteria. The same record may therefore be in A and in B.

Outputs (data/clean/<--out or folder>/, refused if the folder already has files):
  population_a_update.csv  all A rows not in the old population, with reason (empty = to screen) and duplicate_of
  population_b.csv         all B rows, with also_in, reason (empty = to screen) and duplicate_of
  current_population.csv   old population + A and B rows to screen (+ population, also_in, null_doi)
  new_entries.csv          A and B rows to screen (+ population, year, also_in, null_doi, source)
  population_update_log.txt

Usage:
  python update_population.py extraction_15-11-26 --old ../population_11_10_26.csv --orig-raw extraction-26-11-25 --out <new folder>

Titles: map_and_select only recognises a 'document title' column (IEEE, converted .bib). Native Scopus and
Semantic Scholar exports call it 'Title', so that exact column is used as a fallback (never 'Source title').
"""

import argparse
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from clean_data import (convert_bib_to_csvs, doi_null_mask, guess_column, map_and_select,
                        normalize_doi, read_csv_flexible, sort_by_doi)

DATA_RAW_DIR = Path("data") / "raw"
DATA_CLEAN_DIR = Path("data") / "clean"
COLS = ["DOI", "Document title", "Abstract"]
MIN_YEAR = 2025
DBS = ("scopus", "ieee", "acm")


def txt(v):
    """Cell value as str ('' for NaN)."""
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def doi_keys(series: pd.Series) -> pd.Series:
    """clean_data DOI key per row; '' where clean_data counts the DOI as null."""
    s = series.astype(object)
    return normalize_doi(s).where(~doi_null_mask(s), "")


def parse_year(raw):
    m = re.search(r"(19|20)\d{2}", txt(raw))
    return int(m.group(0)) if m else None


def file_year(name):
    m = re.search(r"_(20\d{2})(?=[_.])", name)
    return int(m.group(1)) if m else None


def bib_entry_count(path: Path):
    return len(re.findall(r"^\s*@\w+\s*\{", path.read_text(encoding="utf-8", errors="ignore"), re.M))


def load_csvs(paths):
    """Read csvs like clean_data (read_csv_flexible + map_and_select), sorted by DOI like clean_data.
    Returns list of row dicts (DOI = clean_data key, raw_DOI = as read) and per-file row counts."""
    parts, counts = [], {}
    for p in paths:
        df = read_csv_flexible(p)
        sel = map_and_select(df)
        if sel["Document title"].isna().all():  # native Scopus / Semantic Scholar header: exact 'Title'
            tcol = next((c for c in df.columns if c.strip().lower() == "title"), None)
            if tcol is not None:
                sel["Document title"] = df[tcol]
        year_c = guess_column(df.columns, ["publication year", "year"])  # only needed for the year filter
        years = [parse_year(v) for v in df[year_c]] if year_c else [None] * len(df)
        sel["year"] = [y if y is not None else file_year(p.name) for y in years]
        sel["source"] = p.name
        counts[p.name] = len(sel)
        parts.append(sel)
    if not parts:
        return [], counts
    merged = sort_by_doi(pd.concat(parts, ignore_index=True, sort=False))
    merged["raw_DOI"] = merged["DOI"]
    merged["DOI"] = doi_keys(merged["DOI"])
    rows = merged.to_dict("records")
    for r in rows:
        r["Document title"], r["Abstract"], r["raw_DOI"] = txt(r["Document title"]), txt(r["Abstract"]), txt(r["raw_DOI"])
    return rows, counts


def year_filtered(r):
    """Year filter applies only to rows from update files with a year tag in the name."""
    return file_year(r["source"]) is not None


def load_group(raw_dir: Path, prefix: str):
    """Load every population file starting with prefix; .bib files go through convert_bib_to_csvs."""
    files = sorted(p for p in raw_dir.iterdir()
                   if p.name.startswith(prefix) and p.suffix.lower() == ".csv" and p.name != "merged.csv")
    return load_csvs(files)


def is_blank(s):
    return s is None or str(s).strip() == ""


def write_csv(path: Path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=cols).to_csv(path, index=False)


def split_null(rows):
    """Rows with / without a DOI (clean_data.doi_null_mask)."""
    return [r for r in rows if r["DOI"]], [r for r in rows if not r["DOI"]]


DUP_DOI = "Excluded - Duplicated DOI"
DUP_TITLE = "Excluded - Duplicated title"


def doi_rank(r):
    """Which copy of a record is kept: a published DOI before an arXiv DOI (10.48550/...) before no DOI."""
    if not r["DOI"]:
        return 2
    return 1 if r["DOI"].startswith("10.48550/") else 0


def dedup_population(rows, known_dois, known_titles):
    """One rule for a whole population: two rows are the same record when their DOI key OR their
    normalised title (norm_title) is equal. Rows are processed published DOI -> arXiv DOI -> no DOI
    (stable, so clean_data DOI order is kept within each rank); the first row of a record is kept.

    Rows matching known_dois / known_titles (the old population) are returned separately as overlap
    (match = 'doi' / 'title'); their DOI and title then count as known too.
    Every other row gets reason '' (to screen), DUP_DOI or DUP_TITLE (DOI checked first), and
    duplicate_of = DOI (or title) of the kept row it duplicates.
    Returns (rows_with_reason, overlap_rows)."""
    known_dois, known_titles = set(known_dois), set(known_titles)
    seen_d, seen_t = {}, {}
    out, overlap = [], []
    for r in sorted(rows, key=doi_rank):
        r = dict(r, null_doi=not r["DOI"])
        d, t = r["DOI"], norm_title(r["Document title"])
        if (d and d in known_dois) or (t and t in known_titles):
            r["match"] = "doi" if d and d in known_dois else "title"
            r["duplicate_of"] = d if r["match"] == "doi" else r["Document title"]
            known_dois |= {d} - {""}
            known_titles |= {t} - {""}
            overlap.append(r)
            continue
        if d and d in seen_d:
            r["reason"], r["duplicate_of"] = DUP_DOI, seen_d[d]
        elif t and t in seen_t:
            r["reason"], r["duplicate_of"] = DUP_TITLE, seen_t[t]
        else:
            r["reason"], r["duplicate_of"] = "", ""
        # a duplicate's own DOI / title also point to the kept record (e.g. arXiv DOI of a title duplicate)
        ref = r["duplicate_of"] or d or r["Document title"]
        if d:
            seen_d.setdefault(d, ref)
        if t:
            seen_t.setdefault(t, ref)
        out.append(r)
    return out, overlap


def src_counts(rows):
    return dict(Counter(r["source"] for r in rows))


def db_of(name):
    """Database from a file name: acm / ieee (also 'iee') / scopus."""
    low = name.lower()
    for db, keys in (("acm", ("acm",)), ("ieee", ("ieee", "iee")), ("scopus", ("scopus",))):
        if any(k in low for k in keys):
            return db
    return "?"


def norm_title(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def doi_audit(raw_dois):
    """Format audit of DOI strings as read (before normalisation)."""
    vals = [txt(d) for d in raw_dois]
    filled = [d for d in vals if d.strip()]
    return (f"n={len(vals)} null={len(vals) - len(filled)} "
            f"whitespace={sum(d != d.strip() for d in filled)} "
            f"uppercase={sum(d != d.lower() for d in filled)} "
            f"url/doi:-prefix={sum(bool(re.match(r'\s*(https?://|doi:)', d, re.I)) for d in filled)} "
            f"not-starting-10.={sum(not d.strip().lower().startswith('10.') for d in filled)}")


def parse_xplore_date(s):
    for fmt in ("%d %b %Y", "%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(txt(s).strip(), fmt)
        except ValueError:
            pass
    return None


def a_vs_original(orig_dir: Path, raw_dir: Path, old_df, old_set, a_raw, a_ok, a_null,
                  a_year, a_dedup, a_in_old, a_update, orig_date: datetime, a_prefix: str = "population_a_update"):
    """Per-database breakdown of the A update and consistency checks against the original export."""
    L = []
    # ---- original export, per db (acm = the acm_bib_converted.csv the old population was built from) ----
    orig_files = sorted(p for p in orig_dir.iterdir() if p.suffix.lower() == ".csv" and p.name != "merged.csv")
    orig_rows, orig_counts = load_csvs(orig_files)
    orig = {}
    for r in orig_rows:
        orig.setdefault(db_of(r["source"]), []).append(r)
    orig_dbs = {}  # doi -> set of original dbs
    for r in orig_rows:
        if r["DOI"]:
            orig_dbs.setdefault(r["DOI"], set()).add(db_of(r["source"]))
    orig_titles = {norm_title(r["Document title"]) for r in orig_rows} - {""}

    def tag(dbs):
        return "+".join(sorted(dbs)) if dbs else "(not in orig export)"

    L += ["", "ORIGINAL EXPORT (comparison base)",
          f"Folder: {orig_dir}  files: {orig_counts}",
          "Rows per database: " + ", ".join(f"{db}={len(orig.get(db, []))}" for db in DBS)]
    for p in sorted(orig_dir.glob("*.bib")):
        L.append(f"  {p.name}: {bib_entry_count(p)} @entries in .bib (converted csv is the source used)")

    # old population vs complete original export
    orig_multi = Counter(r["DOI"] for r in orig_rows)
    old_multi = Counter(doi_keys(old_df["DOI"]))
    only_orig = sorted(set(orig_multi) - set(old_multi) - {""})
    only_old = sorted(set(old_multi) - set(orig_multi) - {""})
    L += [f"Old population rows: {len(old_df)}  vs original export rows: {len(orig_rows)}",
          f"Old population = complete original export (same DOI multiset, nulls/dups included): "
          f"{'YES' if orig_multi == old_multi else 'NO'}",
          f"  DOIs only in original export ({len(only_orig)}): {only_orig or '(none)'}",
          f"  DOIs only in old population ({len(only_old)}): {only_old or '(none)'}",
          "  -> A is compared against every record of the original search, incl. those excluded at screening."]

    # ---- per-db pipeline for A ----
    def per(rows):
        return Counter(db_of(r["source"]) for r in rows)
    raw_c, null_c, ok_c, year_c = per(a_raw), per(a_null), per(a_ok), per(a_year)
    within = Counter()
    for db in DBS:
        within[db] = len({r["DOI"] for r in a_year if db_of(r["source"]) == db})
    first_c, inold_c = per(a_dedup), per(a_in_old)
    add24 = per(r for r in a_update if not r["year"] or r["year"] < 2025)
    add25 = per(r for r in a_update if r["year"] == 2025)
    add26 = per(r for r in a_update if r["year"] and r["year"] > 2025)
    hdr = ["db", "raw", "nullDOI", "yearDrop", "kept", "uniqInDB", "firstSeen", "inOld", "add<2025", "add2025", "add>2025", "added"]
    tbl = [hdr]
    for db in DBS + ("TOTAL",):
        g = (lambda c: sum(c[d] for d in DBS)) if db == "TOTAL" else (lambda c, db=db: c[db])
        tbl.append([db, g(raw_c), g(null_c), g(ok_c) - g(year_c), g(year_c), g(within),
                    g(first_c), g(inold_c), g(add24), g(add25), g(add26), g(add24) + g(add25) + g(add26)])
    w = [max(len(str(r[i])) for r in tbl) for i in range(len(hdr))]
    L += ["", "POPULATION A: PER-DATABASE BREAKDOWN",
          "raw=rows in export files (acm: rows of *_bib_converted.csv) | nullDOI=dropped, clean_data.doi_null_mask",
          "yearDrop=year<%d (year-tagged update files only) | add<2025=untagged round (e.g. doctype fix) | kept=with DOI and year ok | uniqInDB=unique DOIs within that db (before cross-db dedup)" % MIN_YEAR,
          "firstSeen=unique after cross-db dedup (first row in clean_data DOI sort order) | inOld=already in old population",
          ""] + ["  ".join(str(c).rjust(w[i]) for i, c in enumerate(r)) for r in tbl]
    upd_dbs = {}
    for r in a_year:
        upd_dbs.setdefault(r["DOI"], set()).add(db_of(r["source"]))
    L += ["Cross-database duplicates within A (DOI found in several dbs): " +
          str(dict(sorted(Counter(tag(s) for s in upd_dbs.values() if len(s) > 1).items())) or "(none)")]

    # ---- overlap matrix ----
    m_first = Counter((tag(orig_dbs.get(r["DOI"])), db_of(r["source"])) for r in a_in_old)
    m_all = Counter((tag(orig_dbs.get(d)), tag(upd_dbs[d])) for d in {r["DOI"] for r in a_in_old})
    L += ["", f"OVERLAP WITH ORIGINAL EXPORT: (original_db, new_db) = N   [total {len(a_in_old)}]",
          "first-seen new db (sums to the overlap total):"]
    L += [f"  ({o}, {n}) = {c}" for (o, n), c in sorted(m_first.items())]
    L += ["full membership (every db the DOI appears in, both sides):"]
    L += [f"  ({o}, {n}) = {c}" for (o, n), c in sorted(m_all.items())]
    L += ["overlap by new db and year: " + str(dict(sorted(Counter((db_of(r['source']), r['year']) for r in a_in_old).items())))]

    # ---- consistency checks ----
    L += ["", "CONSISTENCY CHECKS (A vs original)",
          "DOI rule, all sides (original export, old population, update): imported from clean_data.py",
          "  read_csv_flexible + map_and_select, null = doi_null_mask, key = normalize_doi (strip + lower),",
          "  order = sort_by_doi, keep first; .bib via convert_bib_to_csvs (entry.get('doi'))",
          "DOI format audit (values as read):"]
    for db in DBS:
        L.append(f"  original {db:7} {doi_audit(r['raw_DOI'] for r in orig.get(db, []))}")
    for db in DBS:
        L.append(f"  update   {db:7} {doi_audit(r['raw_DOI'] for r in a_raw if db_of(r['source']) == db)}")
    L.append(f"  old population  {doi_audit(old_df['DOI'])}")
    L += ["Rows with empty title (map_and_select only matches a 'document title' column): " +
          ", ".join(f"original {db}={sum(is_blank(r['Document title']) for r in orig.get(db, []))}" for db in DBS) + " | " +
          ", ".join(f"update {db}={sum(is_blank(r['Document title']) for r in a_raw if db_of(r['source']) == db)}" for db in DBS)]
    for p in sorted(raw_dir.glob(f"{a_prefix}*.bib")):
        conv = p.with_name(p.stem + "_bib_converted.csv")
        n_conv = len(read_csv_flexible(conv)) if conv.exists() else 0
        L.append(f"  {p.name}: {bib_entry_count(p)} @entries in .bib, {n_conv} rows after convert_bib_to_csvs")
    t_added = [r for r in a_update if norm_title(r["Document title"]) in orig_titles]
    L += [f"Added rows whose normalised TITLE is in the original export (possible DOI mismatch): {len(t_added)}"]
    L += [f"  - [{db_of(r['source'])}] ({r['year']}) {r['DOI']}  {r['Document title'][:90]}" for r in t_added]
    t_null = [r for r in a_null if norm_title(r["Document title"]) in orig_titles]
    L += [f"Null-DOI A rows (dropped) whose title is in the original export: {len(t_null)} of {len(a_null)}"]
    L += [f"Year filter: original export years are set by the query; update files are split per year "
          f"(2025 / 2026) and filtered year>={MIN_YEAR} (year column, else file name); files without a year tag "
          f"are not year-filtered. Update years per db: " +
          str(dict(sorted(Counter((db_of(r['source']), r['year']) for r in a_raw).items(), key=str)))]

    # IEEE: date added to Xplore + content types
    ieee_files = sorted(raw_dir.glob(f"{a_prefix}*ieee*.csv"))
    if not ieee_files:
        return L + ["", "IEEE: no population A IEEE files in the update folder"]
    ieee_upd = pd.concat([read_csv_flexible(p) for p in ieee_files], ignore_index=True)
    ieee_orig = pd.concat([read_csv_flexible(p) for p in orig_files if db_of(p.name) == "ieee"], ignore_index=True)
    if "Date Added To Xplore" in ieee_upd.columns:
        ieee_upd["key"] = doi_keys(ieee_upd["DOI"])
        ieee_upd["pyear"] = ieee_upd["Publication Year"].map(parse_year)
        ieee_upd["added"] = ieee_upd["Date Added To Xplore"].map(parse_xplore_date)
        y25 = ieee_upd[(ieee_upd["key"] != "") & (ieee_upd["pyear"] == 2025)]
        st = Counter()
        for k, t in zip(y25["key"], y25["added"]):
            when = "no date" if t is None or pd.isna(t) else (
                "added BEFORE orig search" if t < orig_date else "added ON/AFTER orig search")
            st[("in old" if k in old_set else "new", when)] += 1
        o_dates = [t for t in ieee_orig["Date Added To Xplore"].map(parse_xplore_date) if t]
        latest = f"{max(o_dates):%Y-%m-%d}" if o_dates else "?"
        L += ["", f"IEEE 2025 records by 'Date Added To Xplore' vs original search date {orig_date:%Y-%m-%d} "
                  f"(latest date in original export: {latest})"]
        L += [f"  {k[0]:6} | {k[1]}: {n}" for k, n in sorted(st.items())]
        L += ["  'new' + 'BEFORE' = records in Xplore at search time but not returned then (same query string):",
              "  most likely metadata enriched after the original search (index terms added later); not verifiable here."]
        dt_key = "Document Identifier"
        pre = y25[[k not in old_set and t is not None and not pd.isna(t) and t < orig_date
                   for k, t in zip(y25["key"], y25["added"])]]
        L += ["IEEE content types, original: " + str(ieee_orig[dt_key].value_counts().to_dict()),
              "IEEE content types, update:   " + str(ieee_upd[dt_key].value_counts().to_dict()),
              "IEEE content types of new 2025 records added BEFORE orig search: " + str(pre[dt_key].value_counts().to_dict())]
    return L


def update_population(folder: str, old_path: Path, orig_raw: str = None, orig_date: str = "2025-11-26",
                      out: str = None, a_prefix: str = "population_a_"):
    raw_dir = DATA_RAW_DIR / folder
    out_dir = DATA_CLEAN_DIR / (out or folder)
    if not raw_dir.is_dir():
        raise SystemExit(f"Folder not found: {raw_dir}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Output folder already exists and is not empty, refusing to overwrite: {out_dir}\n"
                         f"Pass a new --out name.")

    # .bib -> *_bib_converted.csv, exactly as clean_data does (only for the update folder).
    # Skipped when every .bib already has an up-to-date converted csv, so raw files are not rewritten needlessly.
    def conv(p):
        return p.with_name(p.stem + "_bib_converted.csv")
    if any(not conv(p).exists() or conv(p).stat().st_mtime < p.stat().st_mtime for p in raw_dir.glob("*.bib")):
        convert_bib_to_csvs(folder)
    orphans = [c.name for c in raw_dir.glob("*_bib_converted.csv")
               if not c.with_name(c.name[:-len("_bib_converted.csv")] + ".bib").exists()]
    if orphans:
        raise SystemExit(f"Converted csv without its .bib (left over from a replaced export?): {orphans}\n"
                         f"Delete them and rerun.")

    # ---- old population ----
    old_df = read_csv_flexible(old_path)
    old_keys = doi_keys(old_df["DOI"])
    old_rows = [{c: txt(r.get(c)) for c in COLS} for r in old_df.to_dict("records")]
    old_null = int((old_keys == "").sum())
    old_dois = Counter(k for k in old_keys if k)
    old_internal_dups = {d: n for d, n in old_dois.items() if n > 1}
    old_set = set(old_dois)

    # ---- group A ----
    a_raw, a_files = load_group(raw_dir, a_prefix)
    a_ok, a_null = split_null(a_raw)

    def too_old(r):
        return year_filtered(r) and (r["year"] is None or r["year"] < MIN_YEAR)
    a_year_drop = [r for r in a_ok if too_old(r)]
    a_year = [r for r in a_ok if not too_old(r)]
    a_year_null = [r for r in a_null if not too_old(r)]
    old_titles = {norm_title(r["Document title"]) for r in old_rows} - {""}

    # A: one rule (DOI key OR normalised title). Rows matching the old population are overlap (not added,
    # not a duplicate removal); the rest are deduplicated within A and marked in 'reason'.
    a_rows, a_old = dedup_population(a_year + a_year_null, old_set, old_titles)
    a_screen = [r for r in a_rows if not r["reason"]]
    a_excl = [r for r in a_rows if r["reason"]]
    # views used by the per-db breakdown (rows with a DOI)
    a_in_old = list({r["DOI"]: r for r in reversed(a_old) if r["DOI"]}.values())  # first row per DOI
    a_update = [r for r in a_screen if r["DOI"]]
    a_dedup = a_in_old + a_update
    a_update_2025 = [r for r in a_update if r["year"] == 2025]
    a_update_new = [r for r in a_update if r["year"] and r["year"] > 2025]
    a_set = {r["DOI"] for r in a_update}
    a_titles = {norm_title(r["Document title"]) for r in a_screen} - {""}

    # ---- group B ----
    b_raw, b_files = load_group(raw_dir, "population_b")
    b_ok, b_null = split_null(b_raw)
    # B: same rule within B only. Overlap with old / A is flagged (also_in), never removed:
    # B rows are screened against the B criteria.
    b_rows, _ = dedup_population(b_ok + b_null, set(), set())
    b_screen = [r for r in b_rows if not r["reason"]]
    b_excl = [r for r in b_rows if r["reason"]]
    for r in b_rows:
        t = norm_title(r["Document title"])
        r["also_in"] = "" if r["reason"] else (
            "old" if (r["DOI"] and r["DOI"] in old_set) or (t and t in old_titles) else
            "A" if (r["DOI"] and r["DOI"] in a_set) or (t and t in a_titles) else "")
    b_in_old = [r for r in b_screen if r["also_in"] == "old"]
    b_in_a = [r for r in b_screen if r["also_in"] == "A"]
    b_new_only = [r for r in b_screen if not r["also_in"]]

    # ---- current population (rows to screen only) ----
    current = [dict(r, population="old", also_in="", null_doi=k == "")  # old kept as-is (incl. its own dups/nulls)
               for r, k in zip(old_rows, old_keys)]
    current += [dict(r, population="A", also_in="") for r in a_screen]
    current += [dict(r, population="B") for r in b_screen]
    new_entries = [r for r in current if r["population"] != "old"]
    for pop, rows in (("A", a_screen), ("B", b_screen)):  # unique by DOI and title within each population
        d = [r["DOI"] for r in rows if r["DOI"]]
        t = [norm_title(r["Document title"]) for r in rows if norm_title(r["Document title"])]
        assert len(d) == len(set(d)), f"duplicate DOIs within new population {pop}"
        assert len(t) == len(set(t)), f"duplicate titles within new population {pop}"
    assert not ({r["DOI"] for r in a_screen if r["DOI"]} & old_set)
    assert not ({norm_title(r["Document title"]) for r in a_screen} & old_titles)
    assert len(a_rows) + len(a_old) == len(a_year) + len(a_year_null)
    assert len(b_rows) == len(b_raw)

    # ---- write csvs ----
    out_cols = ["reason", "duplicate_of", "null_doi", "year", "source"]
    write_csv(out_dir / "current_population.csv", current, COLS + ["population", "also_in", "null_doi"])
    write_csv(out_dir / "population_a_update.csv", a_rows, COLS + out_cols)
    write_csv(out_dir / "population_b.csv", b_rows, COLS + ["also_in"] + out_cols)
    write_csv(out_dir / "new_entries.csv", new_entries, COLS + ["population", "year", "also_in", "null_doi", "source"])

    # ---- log ----
    def miss(rows, key):
        return sum(1 for r in rows if is_blank(r[key]))

    def cnt(rows, val):
        return sum(1 for r in rows if val in (r.get("reason"), r.get("match")))

    def excl_list(rows):
        return [f"- {r['reason'].split(' - ')[1]:16} [{r['source']}] {r['DOI'] or '(null DOI)'} -> {r['duplicate_of']}"
                f"  {r['Document title'][:70]}" for r in rows] or ["(none)"]

    def null_list(rows):
        return [f"- [{r['source']}] ({r['year']}) {r['Document title'][:110]}" for r in rows] or ["(none)"]

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    L = [f"POPULATION UPDATE LOG - {folder}", f"Timestamp: {now}",
         f"Old population: {old_path}", "", "SUMMARY",
         f"Old population rows:                                   {len(old_rows)}",
         f"Current population rows (final):                       {len(current)}",
         f"Net new entries (new_entries.csv):                     {len(new_entries)}",
         "",
         "POPULATION A UPDATE",
         f"Raw rows (all A files):                                {len(a_raw)}",
         f"Missing/null DOIs (all years):                         {len(a_null)}  (of which year>={MIN_YEAR}: {len(a_year_null)})",
         f"Dropped by year filter (< {MIN_YEAR} or no year):             {len(a_year_drop)}  (year-tagged update files only)",
         f"Rows after year filter:                                {len(a_year) + len(a_year_null)}  (with DOI: {len(a_year)}, null DOI: {len(a_year_null)})",
         f"Already in old population (overlap, not re-added):     {len(a_old)}  (by DOI: {cnt(a_old, 'doi')}, by title: {cnt(a_old, 'title')})",
         f"Rows in population_a_update.csv:                       {len(a_rows)}",
         f"  {DUP_DOI}:                     {cnt(a_excl, DUP_DOI)}",
         f"  {DUP_TITLE}:                   {cnt(a_excl, DUP_TITLE)}",
         f"  to screen (reason empty):                            {len(a_screen)}  (with DOI: {len(a_update)}, null DOI: {len(a_screen) - len(a_update)})",
         f"Missing 2025 entries added (2025, not in old, DOI):    {len(a_update_2025)}  (>2025: {len(a_update_new)})",
         "",
         "POPULATION B",
         f"Raw rows (all B files):                                {len(b_raw)}  (with DOI: {len(b_ok)}, null DOI: {len(b_null)})",
         f"Rows in population_b.csv:                              {len(b_rows)}",
         f"  {DUP_DOI}:                     {cnt(b_excl, DUP_DOI)}",
         f"  {DUP_TITLE}:                   {cnt(b_excl, DUP_TITLE)}",
         f"  to screen (reason empty):                            {len(b_screen)}  (with DOI: {sum(1 for r in b_screen if r['DOI'])}, null DOI: {sum(1 for r in b_screen if not r['DOI'])})",
         f"  to screen, also in old population (also_in=old):     {len(b_in_old)}",
         f"  to screen, also in A update (also_in=A):             {len(b_in_a)}",
         f"  to screen, only in B:                                {len(b_new_only)}",
         "",
         "TO SCREEN BY ORIGIN (new_entries.csv)",
         f"A: {len(a_screen)}   B: {len(b_screen)}   (B rows also in old/A are kept; screen them against the B criteria)",
         "",
         "EXTRA CHECKS",
         f"Old population null DOIs: {old_null}; internal duplicate DOIs: {len(old_internal_dups)} (old rows kept as-is in current_population)",
         f"A rows to screen missing title/abstract: {miss(a_screen,'Document title')}/{miss(a_screen,'Abstract')}",
         f"B rows to screen missing title/abstract: {miss(b_screen,'Document title')}/{miss(b_screen,'Abstract')}",
         f"A raw rows per file: {a_files}", f"B raw rows per file: {b_files}",
         f"A rows to screen per source: {src_counts(a_screen)}",
         f"B rows to screen per source: {src_counts(b_screen)}",
         f"A rows to screen by year: {dict(sorted(Counter(r['year'] for r in a_screen).items(), key=str))}",
         ] + (a_vs_original(DATA_RAW_DIR / orig_raw, raw_dir, old_df, old_set, a_raw, a_ok, a_null, a_year,
                            a_dedup, a_in_old, a_update, datetime.strptime(orig_date, "%Y-%m-%d"), a_prefix)
              if orig_raw else []) + [
         "",
         "DETAILS",
         "A: missing DOIs (all years; year shown):"] + null_list(a_null) + [
         "", "A: rows matched to the old population BY TITLE (not by DOI) - check these:"] + [
         f"- [{r['source']}] {r['DOI'] or '(null DOI)'} = old '{r['duplicate_of']}'  {r['Document title'][:80]}"
         for r in a_old if r["match"] == "title"] + [
         "", "A: excluded duplicates (reason -> kept record):"] + excl_list(a_excl) + [
         "", "B: excluded duplicates (reason -> kept record):"] + excl_list(b_excl) + [
         "", "B: rows to screen also in old population / A update:"] + [
         f"- [{r['also_in']}] [{r['source']}] {r['DOI'] or '(null DOI)'}  {r['Document title'][:90]}"
         for r in b_screen if r["also_in"]] + [
         "", f"A: rows dropped by year filter ({len(a_year_drop)}):"] + [
         f"- [{r['source']}] ({r['year']}) {r['DOI']}" for r in a_year_drop] + [
         "", "A: missing 2025 entries added (DOI):"] + [f"- {r['DOI']}" for r in a_update_2025] + [
         "", "B: missing DOIs:"] + null_list(b_null) + [
         "", f"Outputs written to: {out_dir}"]
    (out_dir / "population_update_log.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:48]))


def main():
    ap = argparse.ArgumentParser(description="Update the SMS population with a new extraction folder.")
    ap.add_argument("folder", help="Subfolder in data/raw/, e.g. extraction-17-10-26")
    ap.add_argument("--old", required=True, type=Path, help="Path to the old population csv")
    ap.add_argument("--orig-raw", help="Subfolder in data/raw/ with the original population A export, "
                                       "e.g. extraction-26-11-25 (enables per-db breakdown and checks)")
    ap.add_argument("--orig-date", default="2025-11-26", help="Date of the original search (YYYY-MM-DD)")
    ap.add_argument("--out", help="Output subfolder in data/clean/ (default: same name as folder). "
                                  "Must not exist yet or be empty; existing outputs are never overwritten.")
    ap.add_argument("--a-prefix", default="population_a_",
                    help="File-name prefix of the population A files (default: population_a_)")
    args = ap.parse_args()
    update_population(args.folder, args.old, args.orig_raw, args.orig_date, args.out, args.a_prefix)


if __name__ == "__main__":
    main()
