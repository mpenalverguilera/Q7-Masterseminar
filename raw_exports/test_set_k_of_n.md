# Population B: test-set retrieval (k of n) and identification counts

Search date 15-11-26, closed strings (see `export_log.md`, section 4). Deduplication as in `export_log.md`, section 5.

## 1. Test set: retrieval per source

The test set is fixed in the protocol: 4 papers for the strict reading and 6 for the broader reading. A cell is ✓
when the paper is in that source's export (matched by title in `population_b_*`). A miss (✗) needs a reason:
**not indexed**, meaning the paper is not in that database at all, or **indexed but not matched**, meaning the
paper is in the database but the string did not retrieve it.

| # | Paper | Reading | Scopus | IEEE | ACM | Semantic Scholar | k of 4 | In the pool after deduplication (kept record) |
|---|---|---|:-:|:-:|:-:|:-:|:-:|---|
| 1 | Agent+P: Guiding UI Agents via Symbolic Planning | strict | ✗ | ✗ | ✗ | ✓ | 1 | yes: Semantic Scholar, 10.48550/arxiv.2510.06042 |
| 2 | OS-Sentinel: Towards Safety-Enhanced Mobile GUI Agents via Hybrid Validation in Realistic Workflows | strict | ✓ | ✗ | ✗ | ✓ | 2 | yes: Scopus, 10.18653/v1/2026.acl-long.431 |
| 3 | ShieldAgent: Shielding Agents via Verifiable Safety Policy Reasoning | strict | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2503.22738 |
| 4 | VeriSafe Agent: Safeguarding Mobile GUI Agent via Logic-based Action Verification | strict | ✓ | ✗ | ✓ | ✓ | 3 | yes: ACM, 10.1145/3680207.3765248 |
| 5 | Tree Search for Language Model Agents | broader | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2407.01476 |
| 6 | WebDreamer (Is Your LLM Secretly a World Model of the Internet? Model-Based Planning for Web Agents) | broader | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2411.06559 |
| 7 | Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation | broader | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2410.13232 |
| 8 | LATS (Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models) | broader | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2310.04406 |
| 9 | Agent Q: Advanced Reasoning and Learning for Autonomous AI Agents | broader | ✗ | ✗ | ✗ | ✓ | 1 | yes: Semantic Scholar, 10.48550/arxiv.2408.07199 |
| 10 | ExACT: Teaching AI Agents to Explore with Reflective-MCTS and Exploratory Learning | broader | ✓ | ✗ | ✗ | ✓ | 2 | yes: Semantic Scholar, 10.48550/arxiv.2410.02052 |
| | **Retrieved** | | **8 / 10** | **0 / 10** | **1 / 10** | **10 / 10** | | **10 / 10** |

All 10 are in the pool after deduplication, each exactly once. Where Scopus has the paper without a DOI (rows 3
and 5–8, 10), the Scopus copy is excluded as a title duplicate and the Semantic Scholar copy (arXiv DOI) is kept.

### Reasons for the misses

Each miss was checked in the database itself on 15-11-26 by searching for the exact title without the string.
If the paper was found, the reason would be **indexed but not matched**; if not, it is **not indexed**.

| # | Paper | Scopus | IEEE | ACM |
|---|---|---|---|---|
| 1 | Agent+P | not indexed | not indexed | not indexed |
| 2 | OS-Sentinel | ✓ | not indexed | not indexed |
| 3 | ShieldAgent | ✓ | not indexed | not indexed |
| 4 | VeriSafe Agent | ✓ | not indexed | ✓ |
| 5 | Tree Search for Language Model Agents | ✓ | not indexed | not indexed |
| 6 | WebDreamer | ✓ | not indexed | not indexed |
| 7 | Web Agents with World Models | ✓ | not indexed | not indexed |
| 8 | LATS | ✓ | not indexed | not indexed |
| 9 | Agent Q | not indexed | not indexed | not indexed |
| 10 | ExACT | ✓ | not indexed | not indexed |

All 21 misses are **not indexed** (Scopus 2, IEEE 10, ACM 9); there is no case of indexed but not matched.
Every database retrieved every test paper it indexes, so the strings show no recall loss on the test set.
Semantic Scholar has no misses.

## 2. Identification counts per source

Records as exported (after the interface filters), from `export_log.md`. "To screen" is after deduplication
(`reason` empty in `population_a_update.csv` / `population_b.csv`).

### Population A

| Source | Original search (26-11-25) | Document-type fix (15-11-26) | Update 2025 + 2026 (15-11-26) | Total exported | To screen (new, after dedup) |
|---|---:|---:|---:|---:|---:|
| IEEE | 696 | 0 | 1,028 | 1,724 | 820 |
| Scopus | 98 | 15 | 185 | 298 | 128 |
| ACM | 298 | 8 | 468 | 774 | 373 |
| **Total** | **1,092** | **23** | **1,681** | **2,796** | **1,321** |

The original 1,092 records are kept as they are (they were screened in the first round, and its 21 records
without a DOI are rescreened). Of the 1,704 new records, 351 were already in the original population and 32 are
duplicate DOIs within A.

### Population B

| Source | Exported | Excluded - Duplicated DOI | Excluded - Duplicated title | To screen |
|---|---:|---:|---:|---:|
| Scopus | 112 | 17 | 14 | 81 |
| IEEE (8 runs with results) | 19 | 7 | 0 | 12 |
| ACM | 29 | 0 | 1 | 28 |
| Semantic Scholar | 595 | 46 | 18 | 531 |
| **Total** | **755** | **70** | **33** | **652** |

A duplicate is counted under the source of the excluded copy. The kept copy is the first one with a published
DOI, then an arXiv DOI, then no DOI.
