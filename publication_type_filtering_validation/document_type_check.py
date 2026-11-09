#!/usr/bin/env python3
"""
document_type_check.py

Infers which document/content-type filters produced population_11_10_26.csv.

For every population record it finds the original source(s) in the original export
(data_preprocessing/data/raw/extraction-26-11-25: iee.csv, scopus.csv, acm.bib) and
its document type:
  IEEE   -> 'Document Identifier' (already in iee.csv)
  Scopus -> 'Document Type' / 'Publication Stage' from the non-filtered export
            (original scopus.csv has no type column; joined by EID, then DOI, then title)
  ACM    -> BibTeX entry type + journal / numpages / note (ACM's content type is not exported)

Then, per source, it compares the admitted types with the types of the non-filtered
records (same query, no type filter) inside the original year range that are NOT in the
original export, i.e. the candidates that a type filter would have removed.

Matching reuses the pipeline rules: DOI key = clean_data.normalize_doi (null via
doi_null_mask), title key = update_population.norm_title.

Usage (from the repo root):
  python publication_type_filtering_validation/document_type_check.py
Writes document_type_report.txt and population_document_types.csv next to this script.
"""
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import bibtexparser
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_preprocessing"))
from clean_data import read_csv_flexible  # noqa: E402
from update_population import doi_keys, norm_title, parse_xplore_date, parse_year, txt  # noqa: E402

POP = ROOT / "population_11_10_26.csv"
ORIG = ROOT / "data_preprocessing" / "data" / "raw" / "extraction-26-11-25"
NF = HERE / "non_filtered_search"
ORIG_DATE = datetime(2025, 11, 26)
YEARS = range(2020, 2026)  # original search years
CLEAN_MAX = 2024           # years certainly indexed before the original search


# ---------------------------------------------------------------- loading
def keyed(df, doi_col, title_col):
    df = df.copy()
    df["_doi"] = doi_keys(df[doi_col]).values
    df["_title"] = df[title_col].map(lambda t: norm_title(txt(t))).values
    return df.reset_index(drop=True)


def load_bib(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        db = bibtexparser.load(fh)
    rows = []
    for e in db.entries:
        rows.append({"DOI": e.get("doi", ""), "title": e.get("title", ""), "entry": e.get("ENTRYTYPE", ""),
                     "journal": e.get("journal", ""), "booktitle": e.get("booktitle", ""),
                     "series": e.get("series", ""), "numpages": e.get("numpages", ""),
                     "note": e.get("note", ""), "keywords": e.get("keywords", ""), "year": e.get("year", "")})
    df = pd.DataFrame(rows)
    df["kind"] = df.apply(acm_kind, axis=1)
    df["signal"] = df.apply(acm_venue_signal, axis=1)
    return keyed(df, "DOI", "title")


def acm_kind(r):
    e, j = r["entry"].lower(), r["journal"]
    if e == "article":
        if "Comput. Surv" in j:
            return "journal: ACM Computing Surveys"
        return "journal article" + (" (Just Accepted)" if "accepted" in r["note"].lower() else "")
    if e == "inproceedings":
        n = re.match(r"\d+", str(r["numpages"]))
        if not n:
            return "proceedings paper (no numpages)"
        return "proceedings paper <=4 pages" if int(n.group()) <= 4 else "proceedings paper >4 pages"
    return {"inbook": "book chapter", "book": "book", "proceedings": "proceedings volume"}.get(e, e)


def acm_venue_signal(r):
    """Venue hints for ACM content types that BibTeX does not export (extended abstract, poster, LBR)."""
    v = f"{r['booktitle']} {r['series']}"
    if r["entry"].lower() != "inproceedings":
        return "(not proceedings)"
    if re.search(r"extended abstract", v, re.I):
        return "Extended Abstracts volume"
    if re.search(r"companion", v, re.I):
        return "Companion volume (LBR/poster/demo)"
    if re.search(r"AAMAS", v):
        return "AAMAS main proceedings"
    return "other proceedings"


class Index:
    """DOI-key lookup, title-key fallback (first row wins, as in the pipeline)."""

    def __init__(self, df):
        self.df = df
        self.by_doi, self.by_title = {}, {}
        for i, (d, t) in enumerate(zip(df["_doi"], df["_title"])):
            if d:
                self.by_doi.setdefault(d, i)
            if t:
                self.by_title.setdefault(t, i)

    def find(self, doi, title):
        i = self.by_doi.get(doi) if doi else None
        if i is None and title:
            i = self.by_title.get(title)
        return None if i is None else self.df.iloc[i]

    def contains(self, doi, title):
        return (bool(doi) and doi in self.by_doi) or (bool(title) and title in self.by_title)


# ---------------------------------------------------------------- report helpers
def table(title, counters, cols):
    """counters: {column name: Counter}; rows = union of keys."""
    keys = sorted(set().union(*[c.keys() for c in counters.values()]),
                  key=lambda k: -sum(c[k] for c in counters.values()))
    hdr = ["type"] + cols
    rows = [hdr] + [[str(k)] + [str(counters[c][k]) for c in cols] for k in keys]
    rows.append(["TOTAL"] + [str(sum(counters[c].values())) for c in cols])
    w = [max(len(r[i]) for r in rows) for i in range(len(hdr))]
    out = [title]
    for n, r in enumerate(rows):
        out.append("  " + "  ".join(r[0].ljust(w[0]) if i == 0 else r[i].rjust(w[i]) for i in range(len(r))))
        if n == 0:
            out.append("  " + "  ".join("-" * x for x in w))
    return out


def inference(admitted, missing_clean, window=f"years <= {CLEAN_MAX}"):
    adm = sorted(k for k, v in admitted.items() if v)
    exc = sorted(k for k, v in missing_clean.items() if v and not admitted[k])
    return [f"  ADMITTED (present in original export): {adm}",
            f"  NOT ADMITTED (only among missing records, {window}): {exc or '(none)'}"]


def plain(counter):
    return {str(k): int(v) for k, v in dict(counter).items()}


# ---------------------------------------------------------------- main
def main():
    L = []
    pop = keyed(read_csv_flexible(POP), "DOI", "Document title")

    # original exports
    o_ieee = keyed(read_csv_flexible(ORIG / "iee.csv"), "DOI", "Document Title")
    o_sc = keyed(read_csv_flexible(ORIG / "scopus.csv"), "DOI", "Document Title")
    o_sc["EID"] = o_sc["Link"].astype(str).str.extract(r"eid=([^&]+)")[0]
    o_acm = load_bib(ORIG / "acm.bib")
    oi = {"ieee": Index(o_ieee), "scopus": Index(o_sc), "acm": Index(o_acm)}

    # non-filtered exports
    n_ieee = keyed(pd.concat([read_csv_flexible(p) for p in sorted(NF.glob("ieee_p*_export*.csv"))
                              if "not_matching" not in p.name], ignore_index=True), "DOI", "Document Title")
    n_ieee["year"] = n_ieee["Publication Year"].map(parse_year)
    n_ieee["added"] = n_ieee["Date Added To Xplore"].map(parse_xplore_date)
    n_sc = keyed(pd.concat([read_csv_flexible(p) for p in sorted(NF.glob("scopus*.csv"))], ignore_index=True),
                 "DOI", "Title")
    n_sc.columns = [c.lstrip("﻿") for c in n_sc.columns]
    n_sc["year"] = n_sc["Year"].map(parse_year)
    n_acm = load_bib(NF / "acm.bib")
    n_acm["year"] = pd.Series([parse_year(v) for v in n_acm["year"]], dtype=object)
    ni_sc, ni_acm, ni_ieee = Index(n_sc), Index(n_acm), Index(n_ieee)
    sc_by_eid = {e: i for i, e in enumerate(n_sc["EID"])}

    # ---- per population record ----
    recs = []
    for _, p in pop.iterrows():
        d, t = p["_doi"], p["_title"]
        r = {"DOI": txt(p["DOI"]), "Document title": txt(p["Document title"])}
        src, how = [], []
        ie = oi["ieee"].find(d, t)
        if ie is not None:
            src.append("ieee")
            r["ieee_type"] = ie["Document Identifier"]
            r["year"] = parse_year(ie["Publication Year"])
            nie = ni_ieee.find(ie["_doi"], ie["_title"])
            r["ieee_type_nonfiltered"] = "" if nie is None else nie["Document Identifier"]
        sc = oi["scopus"].find(d, t)
        if sc is not None:
            src.append("scopus")
            j = sc_by_eid.get(sc["EID"])
            ns, via = (n_sc.iloc[j], "eid") if j is not None else (ni_sc.find(sc["_doi"], sc["_title"]), "doi/title")
            if ns is None:
                via = "not found"
            else:
                r["scopus_type"], r["scopus_stage"] = ns["Document Type"], ns["Publication Stage"]
                r.setdefault("year", ns["year"])
            r["scopus_join"] = via
        ac = oi["acm"].find(d, t)
        if ac is not None:
            src.append("acm")
            r.update(acm_entry=ac["entry"], acm_kind=ac["kind"], acm_signal=ac["signal"],
                     acm_venue=ac["journal"] or ac["booktitle"],
                     acm_numpages=ac["numpages"])
            r.setdefault("year", parse_year(ac["year"]))
        r["sources"] = "+".join(src) or "(none)"
        r["matched_by"] = ("doi" if d and any(d in oi[s].by_doi for s in src) else "title") if src else ""
        recs.append(r)
    out = pd.DataFrame(recs)
    cols = ["DOI", "Document title", "year", "sources", "matched_by", "ieee_type", "ieee_type_nonfiltered",
            "scopus_type", "scopus_stage", "scopus_join", "acm_entry", "acm_kind", "acm_signal", "acm_venue",
            "acm_numpages"]
    out = out.reindex(columns=cols)
    out.to_csv(HERE / "population_document_types.csv", index=False)

    # population = the three original exports concatenated (no dedup), so per-source tables
    # count UNIQUE records (first row per DOI key, else per normalised title)
    # a null-DOI row takes the DOI key of a row with the same title, so the same paper exported
    # with a DOI by one database and without by another is counted once
    title_doi = {}
    for d, t in zip(pop["_doi"], pop["_title"]):
        if d and t:
            title_doi.setdefault(t, d)
    ukey = [d or title_doi.get(t) or f"t:{t}" for d, t in zip(pop["_doi"], pop["_title"])]
    uniq = out[~pd.Series(ukey).duplicated().values].reset_index(drop=True)

    def has(s):
        return uniq["sources"].str.contains(s)

    # per-source tables: one row per record of that ORIGINAL export (exact counts; the population
    # is these exports concatenated, and title/DOI dedup cannot tell co-published papers with two
    # DOIs from different papers with the same title)
    def nf_ieee_type(r):
        x = ni_ieee.find(r["_doi"], r["_title"])
        return "" if x is None else x["Document Identifier"]

    def scopus_lookup(r):
        j = sc_by_eid.get(r["EID"])
        if j is not None:
            return n_sc.iloc[j], "eid"
        x = ni_sc.find(r["_doi"], r["_title"])
        return x, ("doi/title" if x is not None else "not found")

    E = {"ieee": pd.DataFrame({"DOI": o_ieee["DOI"], "Document title": o_ieee["Document Title"],
                               "ieee_type": o_ieee["Document Identifier"],
                               "ieee_type_nonfiltered": [nf_ieee_type(r) for _, r in o_ieee.iterrows()]})}
    sl = [scopus_lookup(r) for _, r in o_sc.iterrows()]
    E["scopus"] = pd.DataFrame({"DOI": o_sc["DOI"], "Document title": o_sc["Document Title"],
                                "scopus_type": [None if x is None else x["Document Type"] for x, _ in sl],
                                "scopus_stage": [None if x is None else x["Publication Stage"] for x, _ in sl],
                                "scopus_join": [h for _, h in sl],
                                "year": [None if x is None else x["year"] for x, _ in sl]})
    E["acm"] = pd.DataFrame({"DOI": o_acm["DOI"], "Document title": o_acm["title"], "acm_entry": o_acm["entry"],
                             "acm_kind": o_acm["kind"], "acm_signal": o_acm["signal"],
                             "acm_venue": [j or b for j, b in zip(o_acm["journal"], o_acm["booktitle"])]})

    L += ["DOCUMENT TYPE FILTER CHECK - population_11_10_26", f"Population: {POP.name}  rows={len(out)}",
          f"Original export: {ORIG}", f"Non-filtered exports: {NF}", "",
          "SOURCE ATTRIBUTION (population row -> original export, DOI key then normalised title)",
          f"  population rows {len(out)} = iee.csv {len(o_ieee)} + scopus.csv {len(o_sc)} + acm.bib {len(o_acm)} "
          f"(= {len(o_ieee) + len(o_sc) + len(o_acm)}); unique records {len(uniq)}",
          f"  sources (unique records): {plain(uniq['sources'].value_counts())}",
          f"  matched by (all rows): {plain(out['matched_by'].value_counts())}",
          f"  null-DOI population rows: {int((pop['_doi'] == '').sum())}, of which attributed: "
          f"{int(((pop['_doi'] == '') & (out['sources'] != '(none)')).sum())}",
          f"  unique population records found in each export: ieee={int(has('ieee').sum())}, "
          f"scopus={int(has('scopus').sum())}, acm={int(has('acm').sum())}",
          "  (can exceed the export size: IEEE/ACM co-published papers carry two DOIs)",
          f"  per-source tables below count the original exports: ieee={len(E['ieee'])}, "
          f"scopus={len(E['scopus'])}, acm={len(E['acm'])}"]
    unatt = out[out["sources"] == "(none)"]
    L += [f"  unattributed population rows: {len(unatt)}"] + \
         [f"    - {r['DOI']}  {r['Document title'][:90]}" for _, r in unatt.iterrows()]

    # ---- IEEE ----
    adm = Counter(E["ieee"]["ieee_type"])
    miss = n_ieee[[y in YEARS and not oi["ieee"].contains(d, t)
                   for y, d, t in zip(n_ieee["year"], n_ieee["_doi"], n_ieee["_title"])]]
    before = miss[[a is not None and not pd.isna(a) and a < ORIG_DATE for a in miss["added"]]]
    after = miss.drop(before.index)
    clean = miss[miss["year"] <= CLEAN_MAX]
    L += ["", "=" * 90, "IEEE  (field: Document Identifier)"]
    L += table("", {"population (iee.csv)": adm,
                    "missing, added<orig": Counter(before["Document Identifier"]),
                    "missing, added>=orig": Counter(after["Document Identifier"]),
                    f"missing, year<={CLEAN_MAX}": Counter(clean["Document Identifier"])},
               ["population (iee.csv)", "missing, added<orig", "missing, added>=orig", f"missing, year<={CLEAN_MAX}"])
    L += [f"  check: iee.csv own counts {dict(Counter(o_ieee['Document Identifier']))}",
          f"  population IEEE rows not found in non-filtered export: "
          f"{int((E['ieee']['ieee_type_nonfiltered'] == '').sum())}",
          f"  type changed since original export: "
          f"{int(((E['ieee']['ieee_type_nonfiltered'] != '') & (E['ieee']['ieee_type'] != E['ieee']['ieee_type_nonfiltered'])).sum())}"]
    L += inference(adm, Counter(before["Document Identifier"]), "added to Xplore before the original search")
    L += ["  missing years: " + str(plain(sorted(Counter(miss["year"]).items())))]

    # ---- Scopus ----
    adm = Counter(E["scopus"]["scopus_type"].fillna("(not found in non-filtered)"))
    stage = Counter(E["scopus"]["scopus_stage"].fillna("(not found)"))
    orig_eids = set(o_sc["EID"].dropna())
    miss = n_sc[[y in YEARS and e not in orig_eids and not oi["scopus"].contains(d, t)
                 for y, e, d, t in zip(n_sc["year"], n_sc["EID"], n_sc["_doi"], n_sc["_title"])]]
    clean = miss[miss["year"] <= CLEAN_MAX]
    L += ["", "=" * 90, "SCOPUS  (field: Document Type; original scopus.csv has no type -> joined to non-filtered)"]
    L += [f"  join: {plain(E['scopus']['scopus_join'].value_counts())}"]
    nf_sc = E["scopus"][E["scopus"]["scopus_type"].isna()]
    L += [f"    not found: {r['DOI']}  {r['Document title'][:80]}" for _, r in nf_sc.iterrows()]
    L += table("", {"population": adm, "missing 2020-2025": Counter(miss["Document Type"]),
                    f"missing, year<={CLEAN_MAX}": Counter(clean["Document Type"])},
               ["population", "missing 2020-2025", f"missing, year<={CLEAN_MAX}"])
    L += [f"  publication stage of population records: {plain(stage)}",
          f"  publication stage of missing records: {plain(Counter(miss['Publication Stage']))}"]
    L += inference(adm, Counter(clean["Document Type"]))
    rv = E["scopus"][E["scopus"]["scopus_type"].isin(["Review", "Conference review"])]
    L += [f"  Review / Conference review in population ({len(rv)}):"] + \
         [f"    - [{r['scopus_type']}] ({r['year']}) {r['DOI']}  {r['Document title'][:80]}" for _, r in rv.iterrows()]
    mr = miss[miss["Document Type"].isin(["Review", "Conference review"])]
    L += [f"  Review / Conference review in non-filtered but NOT in original export ({len(mr)}):"] + \
         [f"    - [{r['Document Type']}] ({r['year']}) {txt(r['DOI'])}  {txt(r['Title'])[:80]}" for _, r in mr.iterrows()]

    # ---- ACM ----
    adm_e = Counter(E["acm"]["acm_entry"])
    adm_k = Counter(E["acm"]["acm_kind"])
    adm_s = Counter(E["acm"]["acm_signal"])
    miss = n_acm[[y in YEARS and not oi["acm"].contains(d, t)
                  for y, d, t in zip(n_acm["year"], n_acm["_doi"], n_acm["_title"])]]
    clean = miss[miss["year"] <= CLEAN_MAX]
    L += ["", "=" * 90, "ACM  (BibTeX has no content type; proxies: entry type, journal, numpages, note)"]
    L += table("By BibTeX entry type", {"population (acm.bib)": adm_e, "missing 2020-2025": Counter(miss["entry"]),
                                        f"missing, year<={CLEAN_MAX}": Counter(clean["entry"])},
               ["population (acm.bib)", "missing 2020-2025", f"missing, year<={CLEAN_MAX}"])
    L += inference(adm_e, Counter(clean["entry"]))
    L += table("By derived kind", {"population (acm.bib)": adm_k, "missing 2020-2025": Counter(miss["kind"]),
                                   f"missing, year<={CLEAN_MAX}": Counter(clean["kind"])},
               ["population (acm.bib)", "missing 2020-2025", f"missing, year<={CLEAN_MAX}"])
    L += inference(adm_k, Counter(clean["kind"]))
    L += table("By venue signal", {"population (acm.bib)": adm_s,
               "missing 2020-2025": Counter(miss["signal"]), f"missing, year<={CLEAN_MAX}": Counter(clean["signal"])},
               ["population (acm.bib)", "missing 2020-2025", f"missing, year<={CLEAN_MAX}"])
    surv = re.compile(r"\b(?:survey|systematic (?:literature )?review|literature review|overview|mapping study)\b", re.I)
    ps = E["acm"][E["acm"]["Document title"].str.contains(surv)]
    ms = miss[miss["title"].str.contains(surv) | (miss["kind"] == "journal: ACM Computing Surveys")]
    L += [f"  survey-like titles in population ACM records ({len(ps)}):"] + \
         [f"    - [{r['acm_kind']}] {r['acm_venue'][:40]} | {r['Document title'][:70]}" for _, r in ps.iterrows()]
    L += [f"  survey-like / CSUR records in non-filtered ACM, years 2020-2025, NOT in original ({len(ms)}):"] + \
         [f"    - [{r['kind']}] ({r['year']}) {(r['journal'] or r['booktitle'])[:40]} | {r['title'][:70]}"
          for _, r in ms.iterrows()]
    L += [f"  non-filtered ACM 2020-2025 records: {int(n_acm['year'].isin(YEARS).sum())}, "
          f"in original export: {int(n_acm['year'].isin(YEARS).sum()) - len(miss)}, missing: {len(miss)}",
          "  missing years: " + str(plain(sorted(Counter(miss["year"]).items())))]
    L += [f"  missing records, years <= {CLEAN_MAX} (venue signal | venue | pages | title):"] + \
         [f"    - ({r['year']}) {r['signal'][:14]} | {(r['booktitle'] or r['journal'])[:45]} | {r['numpages']}p | {r['title'][:60]}"
          for _, r in clean.iterrows()]

    L += ["", "Per-record detail: population_document_types.csv"]
    (HERE / "document_type_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
