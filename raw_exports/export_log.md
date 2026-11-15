# Search and export log

Record of every database search behind the raw exports in this folder: the string as typed, the filters,
the count after each filter and the file that holds the export. Counts are the numbers shown by the
database at search time.

Dates are written DD-MM-YY (e.g. 26-11-25 = 26 Nov 2025).

## Overview

| # | Round | Population | Search date | Sources | Records exported | Folder |
|---|---|---|---|---|---|---|
| 1 | Original search | A | 26-11-25 | IEEE, Scopus, ACM | 696 + 98 + 298 = 1,092 | `population_a_26-11-25/` |
| 2 | Document-type fix (Scopus Review / ACM Survey, 2020 – search date) | A | 15-11-26 | Scopus, ACM | 15 + 8 = 23 | `population_a_doctype_fix-15-11-26/` |
| 3 | Update: 2025 catch-up + 2026 (original types) | A | 15-11-26 | IEEE, Scopus, ACM | 1,028 + 185 + 468 = 1,681 | `population_a_update_15-11-26/` |
| 4 | Full search | B | 15-11-26 | Scopus, ACM, IEEE (8 runs), Semantic Scholar | 112 + 29 + 19 + 595 = 755 | `population_b_15-11-26/` |

---

## 1. Population A: original search (26-11-25)

### Counts per filter step

| Step | IEEE | Scopus | ACM |
|---|---:|---:|---:|
| Raw search | 1,589 | 212 | 1,045 |
| Date filter (2020 – 26-11-25) | 745 | 115 | 419 |
| Document type (total only) | **696** | **98** | **298** |

### Document types admitted

| Database | Types |
|---|---|
| IEEE | Conferences, Journals |
| Scopus | Conference paper, Article |
| ACM | Research Article |

### Search strings
Same strings as the update in section 3 (the update reuses them word for word), with the date filter
2020 to the search date.

### Files

| File | Content |
|---|---|
| `ieee_26-11-25-untouched.csv` | IEEE export as downloaded (696) |
| `scopus_26-11-25_untouched.csv` | Scopus export as downloaded (98; title, DOI, link, abstract only) |
| `scopus_26-11-25_metadata_updated_09-11-26.csv` | The same 98 records with full Scopus metadata (built by `publication_type_filtering_validation/map_scopus_metadata.py`; every EID checked). Titles identical; abstracts differ only in the trailing copyright line |
| `acm_26-11-25-untouched.bib` | ACM export as downloaded (298 entries) |
| `acm_26-11-26_fixed.bib` | Same file with line 2939 repaired (see note) |

> **Note: ACM 298, not 297.** The .bib export has 298 entries. Line 2939 (the keywords field of Goel,
> *Towards building Autonomous AI Agents and Robots for Open World Environments*, AAMAS 2024) has a stray
> closing brace (`{continual learning}, neurosymbolic learning, open-world ai}`), so the BibTeX parser skipped the
> entry and the CSV conversion produced 297 rows. The entry is repaired in `acm_26-11-26_fixed.bib`. The
> correct counts are ACM = 298 and total = 1,092. The same paper is in the Scopus export without a DOI, so it
> is deduplicated against that record (by title) during screening.

---

## 2. Population A: document-type fix round (15-11-26)

Amendment agreed with the supervisor (mail of 15-11-26, point 1): reviews are in scope by the criteria, so the
type filter should not decide which of them get in. Scopus Review and ACM Survey are therefore added as one
separate, logged round over 2020 to the search date, with the original strings. Every year is treated the
same, and the update (section 3) stays an update with the original types.

| Database | Type added | Records | Years in export | File |
|---|---|---:|---|---|
| IEEE | none (no review type to add) | 0 | | |
| Scopus | Review | 15 | 2024: 2, 2025: 6, 2026: 6, 2027: 1 | `population_a_scopus_doctype_fix.csv` |
| ACM | Survey | 8 | 2023: 1, 2024: 1, 2025: 2, 2026: 4 | `population_a_acm_doctype_fix.bib` |
| **Total** | | **23** | | |

**Scopus** (Review, English, PUBYEAR 2020–2027)
```
TITLE-ABS-KEY ( ( "autonomous agent" OR "software agent" OR "multi–agent" OR "agentic" OR "bot" OR "robot*" OR "RPA" OR "robotic process automation" ) AND ( "symbolic* plan*" OR "classic* plan*" OR "symbolic* reason*" OR "classic* reason*" ) AND ( "architecture" OR "hybrid" OR "cognitive" OR "neuro–symbolic" OR "neurosymbolic" OR "BDI" OR "belief desire intention" ) ) AND PUBYEAR > 2019 AND PUBYEAR < 2028 AND ( LIMIT-TO ( DOCTYPE , "re" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) )
```
15 entries.

**ACM** (Survey, E-Publication Date 01/01/2020 – 31/12/2027)
```
[[Abstract: "autonomous agent"] OR [Abstract: "software agent"] OR [Abstract: "multi–agent"] OR [Abstract: agentic] OR [Abstract: bot] OR [Abstract: robot*]] AND [[Abstract: plan*] OR [Abstract: reason*]] AND [[Abstract: architecture] OR [Abstract: hybrid] OR [Abstract: cognitive] OR [Abstract: "neuro–symbolic"] OR [Abstract: neurosymbolic] OR [Abstract: bdi] OR [Abstract: "belief desire intention"]] AND [E-Publication Date: (01/01/2020 TO 31/12/2027)]
```
Content type: Survey. 8 entries.

> The superseded first attempt of this round (2020–2025 only: Scopus 8, ACM 4) is in git history
> (`population_a_*_v1_doctype_fix.*`, commit 54cc426).

---

## 3. Population A: update, 2025 catch-up and 2026 (15-11-26)

Same strings as the original search, with the original document types (IEEE adds Early Access Articles,
because Scopus already returns articles in press under "Article"). Reviews and surveys are in section 2.
Each year is run and exported separately.

### Document types admitted

| Database | Types |
|---|---|
| IEEE | Conferences, Journals, Early Access Articles |
| Scopus | Conference paper, Article (`cp`, `ar`) |
| ACM | Research Article |

### Counts

| Database | Run | Records | Types in export | File |
|---|---|---:|---|---|
| IEEE | 2025 | 409 | IEEE Conferences 337, IEEE Journals 66, IET Conferences 6 | `population_a_update_ieee_2025.csv` |
| IEEE | 2026 | 619 | IEEE Conferences 426, IEEE Journals 136, Early Access 41 (IEEE 39, CSEE 1, SGEPRI 1), Additional Conference Content 7, VDE Conferences 4, IET Conferences 4, TUP Journals 1 | `population_a_update_ieee_2026.csv` |
| Scopus | 2025 | 67 | Conference paper 50, Article 17 | `population_a_update_scopus_2025.csv` |
| Scopus | 2026 + 2027 | 118 | Conference paper 87, Article 31 (2026: 108, 2027: 10) | `population_a_update_scopus_2026.csv` |
| ACM | 2025 | 120 | Research Article | `population_a_update_acm_2025.bib` |
| ACM | 2026–2027 | 348 | Research Article | `population_a_update_acm_2026.bib` |
| **Total** | | **1,681** | | |

The IEEE files were exported again on 15-11-26 with the same search. They hold the same records as the
first export of that day; only the row order differs.

### IEEE
Filters: Conferences, Journals, Early Access Articles. Year 2025 → **409**, year 2026 → **619**.
```
(("Abstract": "autonomous agent" OR "Abstract": "software agent" OR "Abstract":"multi–agent" OR "Abstract":"bot" OR "Abstract":"agentic" OR "Abstract":"robotic") AND ("Abstract": "plan*") AND ("Abstract": "architecture" OR "Abstract":"hybrid" OR "Abstract":"cognitive" OR "Abstract":"neuro–symbolic" OR "Abstract":"neurosymbolic" OR "Abstract":"BDI" OR "Abstract":"belief desire intention"))
```

### Scopus
Raw search (all years) 380 → year filter: 2025 79, 2026–2027 136 → document type (cp, ar): 67 and 118.

2025, English, Conference paper 50 + Article 17 → **67**
```
TITLE-ABS-KEY ( ( "autonomous agent" OR "software agent" OR "multi–agent" OR "agentic" OR "bot" OR "robot*" OR "RPA" OR "robotic process automation" ) AND ( "symbolic* plan*" OR "classic* plan*" OR "symbolic* reason*" OR "classic* reason*" ) AND ( "architecture" OR "hybrid" OR "cognitive" OR "neuro–symbolic" OR "neurosymbolic" OR "BDI" OR "belief desire intention" ) ) AND ( LIMIT-TO ( PUBYEAR , "2025" ) ) AND ( LIMIT-TO ( DOCTYPE , "cp" ) OR LIMIT-TO ( DOCTYPE , "ar" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) )
```
2026 + 2027, English, Conference paper 87 + Article 31 → **118**
```
TITLE-ABS-KEY ( ( "autonomous agent" OR "software agent" OR "multi–agent" OR "agentic" OR "bot" OR "robot*" OR "RPA" OR "robotic process automation" ) AND ( "symbolic* plan*" OR "classic* plan*" OR "symbolic* reason*" OR "classic* reason*" ) AND ( "architecture" OR "hybrid" OR "cognitive" OR "neuro–symbolic" OR "neurosymbolic" OR "BDI" OR "belief desire intention" ) ) AND ( LIMIT-TO ( PUBYEAR , "2026" ) OR LIMIT-TO ( PUBYEAR , "2027" ) ) AND ( LIMIT-TO ( DOCTYPE , "cp" ) OR LIMIT-TO ( DOCTYPE , "ar" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) )
```
> The first attempt of this round (with `re`: Scopus 73 and 126; ACM with surveys: 122 and 352) is in git
> history (`population_a_*_v2_*`, commit 54cc426).

### ACM
Two searches with the same string. Only the E-Publication Date changes. Content type: Research Article.
Raw search (all years) 1,569 → E-Publication Date: 2025 166, 2026–2027 475 → content type (Research Article): 120 and 348.

| Run | E-Publication Date | Content type | Records |
|---|---|---|---:|
| 2025 | 01/01/2025 – 31/12/2025 | Research Article | 120 |
| 2026 | 01/01/2026 – 31/12/2027 | Research Article | 348 |

```
[[Abstract: "autonomous agent"] OR [Abstract: "software agent"] OR [Abstract: "multi–agent"] OR [Abstract: agentic] OR [Abstract: bot] OR [Abstract: robot*]] AND [[Abstract: plan*] OR [Abstract: reason*]] AND [[Abstract: architecture] OR [Abstract: hybrid] OR [Abstract: cognitive] OR [Abstract: "neuro–symbolic"] OR [Abstract: neurosymbolic] OR [Abstract: bdi] OR [Abstract: "belief desire intention"]] AND [E-Publication Date: (01/01/2025 TO 31/12/2025)]
```
```
[[Abstract: "autonomous agent"] OR [Abstract: "software agent"] OR [Abstract: "multi–agent"] OR [Abstract: agentic] OR [Abstract: bot] OR [Abstract: robot*]] AND [[Abstract: plan*] OR [Abstract: reason*]] AND [[Abstract: architecture] OR [Abstract: hybrid] OR [Abstract: cognitive] OR [Abstract: "neuro–symbolic"] OR [Abstract: neurosymbolic] OR [Abstract: bdi] OR [Abstract: "belief desire intention"]] AND [E-Publication Date: (01/01/2026 TO 31/12/2027)]
```

---

## 4. Population B: full search (15-11-26)

Strings closed on 15-11-26 (change log in the protocol notes). Scopus is the reference: blocks A / B / C have
30 / 11 / 31 terms. Year filter: 2020 onwards.

### Counts per filter step

| Source | Raw | Year filter | Document type | Exported | File |
|---|---:|---:|---|---:|---|
| Scopus | 195 | 136 (2020–2027) | Conference paper 90, Article 21, Review 1 | **112** | `population_b_scopus.csv` |
| ACM | 40 | 38 (2020–2026) | Research Article 28, Survey 1 | **29** | `population_b_acm.bib` |
| IEEE (9 runs) | 27 | 22 | Conferences / Journals; 3 books discarded | **19** | `population_b_ieee_run1..8.csv` |
| Semantic Scholar | 595 | (in query: 2020-) | no type filter | **595** | `population_b_semantic_scholar.csv` |
| **Total** | | | | **755** | |

### Scopus (reference)
Interface filters: English; document type = Conference paper, Article, Review; PUBYEAR 2020–2027.
```
TITLE-ABS-KEY ( ( "GUI agent*" OR "graphical user interface*" OR "web agent*" OR "web environment*" OR "computer-use agent*" OR "computer use agent*" OR "computer-using agent*" OR "desktop agent*" OR "browser agent*" OR "UI agent*" OR "app agent*" OR "OS agent*" OR "GUI automation" OR "UI automation" OR "web automation" OR "web navigation" OR "GUI navigation" OR "robotic process automation" OR "RPA" OR "business process automation" OR "workflow automation" OR "software bot*" OR "WebArena" OR "VisualWebArena" OR "OSWorld" OR "Mind2Web" OR "MiniWoB" OR "AndroidWorld" OR "Windows Agent Arena" OR "WebShop" ) AND ( agent* OR "large language model*" OR "LLM" OR "LLMs" OR "language model*" OR "foundation model*" OR "vision-language" OR "vision language model*" OR "VLM" OR multimodal OR "reinforcement learning" ) AND ( symbolic OR "neuro-symbolic" OR neurosymbolic OR "PDDL" OR "classical planning" OR "automated planning" OR "AI planning" OR "planning domain" OR "hierarchical task network" OR "HTN" OR "formal verification" OR "formal method*" OR "model checking" OR "temporal logic" OR "runtime verification" OR "runtime monitor*" OR "plan verification" OR verifier OR "cognitive architecture*" OR "belief-desire-intention" OR "BDI" OR "state machine*" OR "finite-state" OR "transition graph" OR "transition system*" OR "world model*" OR "tree search" OR "Monte Carlo tree search" OR "MCTS" OR lookahead OR "look-ahead" ) ) AND ( LIMIT-TO ( DOCTYPE , "cp" ) OR LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "re" ) ) AND PUBYEAR > 2019 AND PUBYEAR < 2028
```
195 raw → 136 after the year filter → 112 after the type filter (Conference paper 90, Article 21, Review 1).

### ACM Digital Library
Content type: Research Article, Survey. Wildcards inside quotes are ignored by ACM, so singular and plural forms are written out.
```
[[Abstract: "gui agent"] OR [Abstract: "gui agents"] OR [Abstract: "graphical user interface"] OR [Abstract: "graphical user interfaces"] OR [Abstract: "web agent"] OR [Abstract: "web agents"] OR [Abstract: "web environment"] OR [Abstract: "web environments"] OR [Abstract: "computer-use agent"] OR [Abstract: "computer-use agents"] OR [Abstract: "computer use agent"] OR [Abstract: "computer use agents"] OR [Abstract: "computer-using agent"] OR [Abstract: "computer-using agents"] OR [Abstract: "desktop agent"] OR [Abstract: "desktop agents"] OR [Abstract: "browser agent"] OR [Abstract: "browser agents"] OR [Abstract: "ui agent"] OR [Abstract: "ui agents"] OR [Abstract: "app agent"] OR [Abstract: "app agents"] OR [Abstract: "os agent"] OR [Abstract: "os agents"] OR [Abstract: "gui automation"] OR [Abstract: "ui automation"] OR [Abstract: "web automation"] OR [Abstract: "web navigation"] OR [Abstract: "gui navigation"] OR [Abstract: "robotic process automation"] OR [Abstract: rpa] OR [Abstract: "business process automation"] OR [Abstract: "workflow automation"] OR [Abstract: "software bot"] OR [Abstract: "software bots"] OR [Abstract: webarena] OR [Abstract: visualwebarena] OR [Abstract: osworld] OR [Abstract: mind2web] OR [Abstract: miniwob] OR [Abstract: androidworld] OR [Abstract: "windows agent arena"] OR [Abstract: webshop]] AND [[Abstract: agent*] OR [Abstract: "large language model"] OR [Abstract: "large language models"] OR [Abstract: llm] OR [Abstract: llms] OR [Abstract: "language model"] OR [Abstract: "language models"] OR [Abstract: "foundation model"] OR [Abstract: "foundation models"] OR [Abstract: "vision-language"] OR [Abstract: "vision language model"] OR [Abstract: "vision language models"] OR [Abstract: vlm] OR [Abstract: multimodal] OR [Abstract: "reinforcement learning"]] AND [[Abstract: symbolic] OR [Abstract: "neuro-symbolic"] OR [Abstract: neurosymbolic] OR [Abstract: pddl] OR [Abstract: "classical planning"] OR [Abstract: "automated planning"] OR [Abstract: "ai planning"] OR [Abstract: "planning domain"] OR [Abstract: "hierarchical task network"] OR [Abstract: htn] OR [Abstract: "formal verification"] OR [Abstract: "formal method"] OR [Abstract: "formal methods"] OR [Abstract: "model checking"] OR [Abstract: "temporal logic"] OR [Abstract: "runtime verification"] OR [Abstract: "runtime monitor"] OR [Abstract: "runtime monitoring"] OR [Abstract: "plan verification"] OR [Abstract: verifier] OR [Abstract: "cognitive architecture"] OR [Abstract: "cognitive architectures"] OR [Abstract: "belief-desire-intention"] OR [Abstract: bdi] OR [Abstract: "state machine"] OR [Abstract: "state machines"] OR [Abstract: "finite-state"] OR [Abstract: "transition graph"] OR [Abstract: "transition system"] OR [Abstract: "transition systems"] OR [Abstract: "world model"] OR [Abstract: "world models"] OR [Abstract: "tree search"] OR [Abstract: "monte carlo tree search"] OR [Abstract: mcts] OR [Abstract: lookahead] OR [Abstract: "look-ahead"]]
```
40 raw → 38 after the year filter (2020–2026) → 29 after the content type filter (Research Article 28, Survey 1).

### Semantic Scholar
Bulk search API, year 2020-, no type filter (`+` = AND, `|` = OR; plurals are matched by the engine, so one form per term).
```python
Q = '("GUI agent" | "graphical user interface" | "web agent" | "web environment" | "computer-use agent" | "computer use agent" | "computer-using agent" | "desktop agent" | "browser agent" | "UI agent" | "app agent" | "OS agent" | "GUI automation" | "UI automation" | "web automation" | "web navigation" | "GUI navigation" | "robotic process automation" | RPA | "business process automation" | "workflow automation" | "software bot" | WebArena | VisualWebArena | OSWorld | Mind2Web | MiniWoB | AndroidWorld | "Windows Agent Arena" | WebShop) + (agent | "large language model" | LLM | LLMs | "language model" | "foundation model" | "vision-language" | "vision language model" | VLM | multimodal | "reinforcement learning") + (symbolic | "neuro-symbolic" | neurosymbolic | PDDL | "classical planning" | "automated planning" | "AI planning" | "planning domain" | "hierarchical task network" | HTN | "formal verification" | "formal method" | "model checking" | "temporal logic" | "runtime verification" | "runtime monitor" | "plan verification" | verifier | "cognitive architecture" | "belief-desire-intention" | BDI | "state machine" | "finite-state" | "transition graph" | "transition system" | "world model" | "tree search" | "Monte Carlo tree search" | MCTS | lookahead | "look-ahead")'
url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
params = {"query": Q, "year": "2020-",
          "fields": "title,abstract,year,venue,authors,externalIds,citationCount,publicationTypes"}
```
**595** entries.

### IEEE Xplore
Command Search allows at most 25 terms and 10 wildcards per query. Blocks A and C are each split into three
chunks, and every run is (Ai) AND (B) AND (Cj), so there are 9 runs. Admitted types: Conferences, Journals,
Early Access Articles. Year 2020-.

**Blocks**
```
B:  "Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*"

A1 (10 terms, 5 wildcards): "Abstract":"GUI agent*" OR "Abstract":"web environment*" OR "Abstract":"computer-using agent*" OR "Abstract":"UI agent*" OR "Abstract":"software bot*" OR "Abstract":"web automation" OR "Abstract":"robotic process automation" OR "Abstract":"workflow automation" OR "Abstract":OSWorld OR "Abstract":AndroidWorld

A2 (10 terms, 4 wildcards): "Abstract":"graphical user interface*" OR "Abstract":"computer-use agent*" OR "Abstract":"desktop agent*" OR "Abstract":"app agent*" OR "Abstract":"GUI automation" OR "Abstract":"web navigation" OR "Abstract":RPA OR "Abstract":WebArena OR "Abstract":Mind2Web OR "Abstract":"Windows Agent Arena"

A3 (10 terms, 4 wildcards): "Abstract":"web agent*" OR "Abstract":"computer use agent*" OR "Abstract":"browser agent*" OR "Abstract":"OS agent*" OR "Abstract":"UI automation" OR "Abstract":"GUI navigation" OR "Abstract":"business process automation" OR "Abstract":VisualWebArena OR "Abstract":MiniWoB OR "Abstract":WebShop

C1 (11 terms, 2 wildcards): "Abstract":"formal method*" OR "Abstract":"state machine*" OR "Abstract":symbolic OR "Abstract":PDDL OR "Abstract":"AI planning" OR "Abstract":HTN OR "Abstract":"temporal logic" OR "Abstract":verifier OR "Abstract":"finite-state" OR "Abstract":"Monte Carlo tree search" OR "Abstract":"look-ahead"

C2 (10 terms, 2 wildcards): "Abstract":"runtime monitor*" OR "Abstract":"transition system*" OR "Abstract":"neuro-symbolic" OR "Abstract":"classical planning" OR "Abstract":"planning domain" OR "Abstract":"formal verification" OR "Abstract":"runtime verification" OR "Abstract":"belief-desire-intention" OR "Abstract":"transition graph" OR "Abstract":MCTS

C3 (10 terms, 2 wildcards): "Abstract":"cognitive architecture*" OR "Abstract":"world model*" OR "Abstract":neurosymbolic OR "Abstract":"automated planning" OR "Abstract":"hierarchical task network" OR "Abstract":"model checking" OR "Abstract":"plan verification" OR "Abstract":BDI OR "Abstract":"tree search" OR "Abstract":lookahead
```

**Runs**

| Run | Blocks | Raw | Year 2020- | Content type | Exported | File |
|---|---|---:|---:|---|---:|---|
| 1 | A1 · B · C1 | 2 | 2 | 2 Conferences (2023–26), no filter needed | 2 | `population_b_ieee_run1.csv` |
| 2 | A1 · B · C2 | 2 | 1 | 1 Conference paper | 1 | `population_b_ieee_run2.csv` |
| 3 | A1 · B · C3 | 4 | 3 | 2 Conferences, 1 Book (discarded) | 2 | `population_b_ieee_run3.csv` |
| 4 | A2 · B · C1 | 5 | 5 | 4 Conferences, 1 Journal (2023–26), no filter needed | 5 | `population_b_ieee_run4.csv` |
| 5 | A2 · B · C2 | 1 | 1 | 1 Conference (2026), no filter needed | 1 | `population_b_ieee_run5.csv` |
| 6 | A2 · B · C3 | 4 | 2 | 1 Conference, 1 Book (discarded) | 1 | `population_b_ieee_run6.csv` |
| 7 | A3 · B · C1 | 6 | 5 | 5 Conferences | 5 | `population_b_ieee_run7.csv` |
| 8 | A3 · B · C2 | 2 | 2 | 2 Conferences (2026), no filter needed | 2 | `population_b_ieee_run8.csv` |
| 9 | A3 · B · C3 | 1 | 1 | 1 Book (discarded) | 0 | (no file) |
| | | **27** | **22** | | **19** | |

<details><summary>Run strings as typed</summary>

Run 1
```
("Abstract":"GUI agent*" OR "Abstract":"web environment*" OR "Abstract":"computer-using agent*" OR "Abstract":"UI agent*" OR "Abstract":"software bot*" OR "Abstract":"web automation" OR "Abstract":"robotic process automation" OR "Abstract":"workflow automation" OR "Abstract":OSWorld OR "Abstract":AndroidWorld) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"formal method*" OR "Abstract":"state machine*" OR "Abstract":symbolic OR "Abstract":PDDL OR "Abstract":"AI planning" OR "Abstract":HTN OR "Abstract":"temporal logic" OR "Abstract":verifier OR "Abstract":"finite-state" OR "Abstract":"Monte Carlo tree search" OR "Abstract":"look-ahead")
```
Run 2
```
("Abstract":"GUI agent*" OR "Abstract":"web environment*" OR "Abstract":"computer-using agent*" OR "Abstract":"UI agent*" OR "Abstract":"software bot*" OR "Abstract":"web automation" OR "Abstract":"robotic process automation" OR "Abstract":"workflow automation" OR "Abstract":OSWorld OR "Abstract":AndroidWorld) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"runtime monitor*" OR "Abstract":"transition system*" OR "Abstract":"neuro-symbolic" OR "Abstract":"classical planning" OR "Abstract":"planning domain" OR "Abstract":"formal verification" OR "Abstract":"runtime verification" OR "Abstract":"belief-desire-intention" OR "Abstract":"transition graph" OR "Abstract":MCTS)
```
Run 3
```
("Abstract":"GUI agent*" OR "Abstract":"web environment*" OR "Abstract":"computer-using agent*" OR "Abstract":"UI agent*" OR "Abstract":"software bot*" OR "Abstract":"web automation" OR "Abstract":"robotic process automation" OR "Abstract":"workflow automation" OR "Abstract":OSWorld OR "Abstract":AndroidWorld) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"cognitive architecture*" OR "Abstract":"world model*" OR "Abstract":neurosymbolic OR "Abstract":"automated planning" OR "Abstract":"hierarchical task network" OR "Abstract":"model checking" OR "Abstract":"plan verification" OR "Abstract":BDI OR "Abstract":"tree search" OR "Abstract":lookahead)
```
Run 4
```
(("Abstract":"graphical user interface*" OR "Abstract":"computer-use agent*" OR "Abstract":"desktop agent*" OR "Abstract":"app agent*" OR "Abstract":"GUI automation" OR "Abstract":"web navigation" OR "Abstract":RPA OR "Abstract":WebArena OR "Abstract":Mind2Web OR "Abstract":"Windows Agent Arena") AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"formal method*" OR "Abstract":"state machine*" OR "Abstract":symbolic OR "Abstract":PDDL OR "Abstract":"AI planning" OR "Abstract":HTN OR "Abstract":"temporal logic" OR "Abstract":verifier OR "Abstract":"finite-state" OR "Abstract":"Monte Carlo tree search" OR "Abstract":"look-ahead"))
```
Run 5
```
("Abstract":"graphical user interface*" OR "Abstract":"computer-use agent*" OR "Abstract":"desktop agent*" OR "Abstract":"app agent*" OR "Abstract":"GUI automation" OR "Abstract":"web navigation" OR "Abstract":RPA OR "Abstract":WebArena OR "Abstract":Mind2Web OR "Abstract":"Windows Agent Arena") AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"runtime monitor*" OR "Abstract":"transition system*" OR "Abstract":"neuro-symbolic" OR "Abstract":"classical planning" OR "Abstract":"planning domain" OR "Abstract":"formal verification" OR "Abstract":"runtime verification" OR "Abstract":"belief-desire-intention" OR "Abstract":"transition graph" OR "Abstract":MCTS)
```
Run 6
```
("Abstract":"graphical user interface*" OR "Abstract":"computer-use agent*" OR "Abstract":"desktop agent*" OR "Abstract":"app agent*" OR "Abstract":"GUI automation" OR "Abstract":"web navigation" OR "Abstract":RPA OR "Abstract":WebArena OR "Abstract":Mind2Web OR "Abstract":"Windows Agent Arena") AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"cognitive architecture*" OR "Abstract":"world model*" OR "Abstract":neurosymbolic OR "Abstract":"automated planning" OR "Abstract":"hierarchical task network" OR "Abstract":"model checking" OR "Abstract":"plan verification" OR "Abstract":BDI OR "Abstract":"tree search" OR "Abstract":lookahead)
```
Run 7
```
("Abstract":"web agent*" OR "Abstract":"computer use agent*" OR "Abstract":"browser agent*" OR "Abstract":"OS agent*" OR "Abstract":"UI automation" OR "Abstract":"GUI navigation" OR "Abstract":"business process automation" OR "Abstract":VisualWebArena OR "Abstract":MiniWoB OR "Abstract":WebShop) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"formal method*" OR "Abstract":"state machine*" OR "Abstract":symbolic OR "Abstract":PDDL OR "Abstract":"AI planning" OR "Abstract":HTN OR "Abstract":"temporal logic" OR "Abstract":verifier OR "Abstract":"finite-state" OR "Abstract":"Monte Carlo tree search" OR "Abstract":"look-ahead" )
```
Run 8
```
("Abstract":"web agent*" OR "Abstract":"computer use agent*" OR "Abstract":"browser agent*" OR "Abstract":"OS agent*" OR "Abstract":"UI automation" OR "Abstract":"GUI navigation" OR "Abstract":"business process automation" OR "Abstract":VisualWebArena OR "Abstract":MiniWoB OR "Abstract":WebShop) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"runtime monitor*" OR "Abstract":"transition system*" OR "Abstract":"neuro-symbolic" OR "Abstract":"classical planning" OR "Abstract":"planning domain" OR "Abstract":"formal verification" OR "Abstract":"runtime verification" OR "Abstract":"belief-desire-intention" OR "Abstract":"transition graph" OR "Abstract":MCTS)
```
Run 9
```
("Abstract":"web agent*" OR "Abstract":"computer use agent*" OR "Abstract":"browser agent*" OR "Abstract":"OS agent*" OR "Abstract":"UI automation" OR "Abstract":"GUI navigation" OR "Abstract":"business process automation" OR "Abstract":VisualWebArena OR "Abstract":MiniWoB OR "Abstract":WebShop) AND ("Abstract":agent OR "Abstract":LLM OR "Abstract":"language model*") AND ("Abstract":"cognitive architecture*" OR "Abstract":"world model*" OR "Abstract":neurosymbolic OR "Abstract":"automated planning" OR "Abstract":"hierarchical task network" OR "Abstract":"model checking" OR "Abstract":"plan verification" OR "Abstract":BDI OR "Abstract":"tree search" OR "Abstract":lookahead)
```
</details>

---

## 5. Processing results (15-11-26)

Run: `python update_population.py extraction_15-11-26 --old ../population_11_10_26.csv --orig-raw extraction-26-11-25`
(in `data_preprocessing/`). Outputs and the full log are in `data_preprocessing/data/clean/extraction_15-11-26/`.

**Deduplication rule.** Within each population, two records are the same when their DOI or their standardised title
(lower case, letters and digits only) matches. Records without a DOI are matched by title only, because a missing
DOI is not an exclusion criterion. The kept copy is the one with a published DOI, then an arXiv DOI, then no DOI.
- **A:** records already in the original population (DOI or title) are not added again. This is overlap, not a
  duplicate removal, so they are not in `population_a_update.csv`. The remaining records are deduplicated within A
  (doctype-fix round + update together).
- **B:** deduplicated within B only. Records also in the original population or in A stay in B, flagged in
  `also_in`, because B is screened against its own criteria.
- In `population_a_update.csv` and `population_b.csv`, the `reason` column is empty for records to screen, or
  `Excluded - Duplicated DOI` / `Excluded - Duplicated title`. `duplicate_of` names the kept record.

### Population A

| Round | Exported | Already in original population | Excluded - Duplicated DOI | Excluded - Duplicated title | **To screen** |
|---|---:|---:|---:|---:|---:|
| Document-type fix (section 2) | 23 | 1 | 0 | 0 | **22** |
| Update (section 3) | 1,681 | 350 | 32 | 0 | **1,299** (22 without DOI) |
| **Total** | **1,704** | **351** | **32** | **0** | **1,321** |

- The overlap includes 22 title-only matches: 20 ACM records without a DOI, and 2 with a new DOI whose title is
  in the original pool. These are DRAE (original Scopus record without a DOI, among the 21 to rescreen) and
  *Agentic AI: A Paradigm Shift in Autonomous Decision-Making and Intelligent Systems* (two IEEE DOIs).
- The document-type round record already in the original pool: *Cognitive Architectures in Autonomous
  Robotics: A Systematic Review* (Scopus Review, found by the original search through another database).

### Population B

| Source | Exported | Excluded - Duplicated DOI | Excluded - Duplicated title | **To screen** |
|---|---:|---:|---:|---:|
| Scopus | 112 | 17 | 14 | **81** |
| ACM | 29 | 0 | 1 | **28** |
| IEEE | 19 | 7 | 0 | **12** |
| Semantic Scholar | 595 | 46 | 18 | **531** |
| **Total** | **755** | **70** | **33** | **652** |

The source shown is the copy that was processed; the kept copy of a cross-source duplicate is
counted under its own source. Of the 652 records to screen, 114 have no DOI and 14 have no abstract (Semantic
Scholar). 7 are also in the A update and 1 in the original population (kept in B, `also_in`). The
33 title duplicates include 14 preprint / published pairs (the arXiv copy is excluded). All 10 test-set papers
are among the records to screen.

### Population totals

| | Records |
|---|---:|
| Original population (unchanged, incl. its 25 records without DOI) | 1,092 |
| A to screen | 1,321 |
| B to screen | 652 |
| **Current population** (`current_population.csv`) | **3,065** |

### Random sample of population B for the double screening

50 records drawn from the 652 B records to screen (`reason` empty), seed 42:
`python raw_exports/random_subset.py` → `raw_exports/population_b_subset_n50_seed42.csv`.
