# Notes for the revision

Found while rebuilding the LaTeX source from the report of 28 March 2026.
Nothing listed here was changed: the source reproduces the report as it is.
Section numbers are those of the report.

## 1 Typography

1. **En dash used as a hyphen.** About 120 compound words are written with `--` (LLM--based, state--of--the--art, decision--making, long--horizon, high--level). The same words also appear with a hyphen (long-horizon, neuro-symbolic, self-correction, flexibility-compliance, high-level). Search the section files for `--` between letters and replace it by `-`. The four number ranges (2020--2025, 0--4) are correct as they are.
2. **Search strings in Table 1.** They contain the same en dashes: `TITLE--ABS--KEY`, `"multi--agent"`, `"neuro--symbolic"`. A reader who copies a string gets a different query. Use plain hyphens there.
3. **Em dashes.** Two in Section 4.2 ("research---shifting Enterprise RPA towards cognitive automation---the data").
4. **Quotation marks.** Straight quotes in the abstract. In Section 1.1 the quotation that opens before "flexibility--compliance dilemma." is never closed. In Section 2.4 (Cognitive Architectures) the quotation "mental state," closes with a straight quote.
5. **Lines running into the margin** in the seminar layout on pages 6, 7, 9, 19, 24, 26 and 28. They come from long unbreakable compounds and from ties before citations.

## 2 Wording

| Where | Text in the report | Remark |
|---|---|---|
| Abstract | "While Traditional Robotic Process Automation" | capital T |
| 1 | "Robotic Process Automation (RPA), delivers" | comma |
| 1 | "LLM--based agent are entrusted" | agents |
| 2.1 | "in a iterative process" | an |
| 2.2 | "An LM suggested exclusions" | LLM elsewhere; also "in LMs" in 2.4 |
| 2.2 | "This suggestions where based on" | These, were |
| 2.2 | "for reproducibility. mp" | stray "mp" at the end of the paragraph |
| 2.3 | "Petersen et at." | et al. |
| 2.4 | "or LTL constraints [43])." | closing parenthesis without an opening one |
| 2.4 | "that can be used by symbolic reasoning layer" | article missing |
| 2.4 | "needed for ongoing execution cycle" | article missing |
| 2.4 | "Correction loops on agent's own thoughts" | article missing |
| 2.6 | "peer--reviewed databases (IEEE Xplore, ACL, Scopus)" | the search used the ACM Digital Library |
| 2.6 | "By excluding non--peer--reviewed, this study" | noun missing |
| 3.2 | "Knowledge-intensive BPM represent only 3.6%" | represents |
| 3.2 | "The research is being drived by five major drivers" | driven |
| 3.3 | "Safety and Compliance, it accounts for roughly 50.0%" | two sentences joined by a comma |
| 3.4 | heading "Quality Assesment" | Assessment |
| 3.4 | "validity requirements [51])." | closing parenthesis without an opening one |
| 4.1 | "This can be infered", "this arguement" | inferred, argument |
| 4.3 | "the fragility in neural-symbolic integration is that it results from internal failures" | sentence does not parse |

## 3 Content to check

1. **Two citations in Section 3.2.** "niche applications such as narrative planning [66] and dialogue management [11]" points to Xu et al. (symbolic goal learning for instruction following) and Chaput et al. (ethical behaviour). Section 2.4 cites [19] (Farrell and Ware) for narrative planning and [26] (Ichida and Meneguzzi) for dialogue.
2. **Names of categories vary** between the classification scheme in Section 2.4 and the results:
   - "Embodied AI / Robotics", "Embodied AI and Robotics", "Embodied AI/Robotics"
   - "Knowledge-Intensive BPM", "Knowledge-intensive BPM"
   - "Specialised Cognitive Domains", "Specialised Domains"
   - "Intrinsic", "Intrinsic Reflection"
   - "Multi--Agent Audit", "Multi-Agent Auditing"; "Agent--Based Auditing", "Agent-Based Auditing"
3. **Number of challenge categories.** Section 2.4 defines six. Figure 4 and the heatmaps show eight, with Agent Capabilities and Data Inefficiency, which Section 4.2 also discusses. Section 3.2 speaks of "five major drivers".

## 4 Bibliography

1. **Two papers are listed twice.** Entries 34 and 35 are the same paper (keys `Keller2025-pw` and `Keller2025-oq`), and so are 59 and 60 (`10.1109/IROS51168.2021.9635941` and `Silver2021-gz`). The text cites [34], [59] and [60].
2. **Fourteen entries are listed but never cited** in the text. A journal lists only cited works, so cite them where they belong (for example in a table of the 61 primary studies) or drop them:

   | No. | Key |
   |---|---|
   | 3 | `Alemu_Moges2021-vn` |
   | 4 | `10186507` |
   | 6 | `Capitanelli2024-wz` |
   | 7 | `Chahar2025-pe` |
   | 14 | `Chitnis2022-zh` |
   | 25 | `Harshavardhan2025-rk` |
   | 27 | `Ichida2025-mn` |
   | 35 | `Keller2025-oq` |
   | 40 | `Lorang2024-rb` |
   | 42 | `Lu2025-nk` |
   | 46 | `Navarro2025-wu` |
   | 50 | `Pallagani2024-av` |
   | 57 | `Schellenberg2025-pz` |
   | 62 | `11093114` |

3. **Entry 51 (Petersen et al.).** The `doi` field holds a full web address, so the list prints "https://doi.org/https://doi.org/10.1016/j.infsof.2015.03.007".
4. **DOI printed twice** in entries 1, 30, 59, 61 and 63, because `doi` and `url` hold the same address.
5. **Acronyms lose their capitals** in titles ("llm", "pddl", "bdi", "gui", "rpa", "gnn" in entries 12, 17, 21, 28, 30, 53, 61 and 62). Protect them with braces in the `.bib` file, for example `{LLM}`.
6. **Page ranges of the ACM proceedings entries** print as "p. 354-362" with a single "p." (entries 2, 13, 21, 28, 49, 58, 59, 63, 69). The `.bib` file has a typographic dash in the range; write `354--362`.
7. **Entry 4 (Fastbot).** The title ends with the company name: "... test generation system : Beijing bytedance network technology co., ltd."
8. **Entries 27, 47 and 64** print an article number in parentheses without a volume, for example "(3770857)".
9. **Entry 56** has the page range "1-1".
10. **Five entries were rebuilt** from the printed list and need proper exports: 12, 53, 59, 68 and 69 (see `README.md`).
