# Long-Horizon Task Planning for Autonomous Agents with Hybrid Architecture: LaTeX source

The LaTeX project of the seminar report was lost when the TUM ShareLaTeX project was deleted.
This source was rebuilt on 26 November 2026, with Claude, from three things:

- the report PDF of 28 March 2026 (`Long_Horizon_Task_Planning_for_Autonomous_Agents_with_Hybrid_Architecture__a_Systematic_Mapping_Study.pdf` in the root of `github.com/mpenalverguilera/Q7-Masterseminar`),
- `bibliography/references.bib` in that repository,
- the figure files in `data_representation/` in that repository.

The text was taken from the PDF by script, not retyped, and nothing in it was corrected.
`NOTES_FOR_REVISION.md` lists what should be fixed in the next version.

## Files

| File | Content |
|---|---|
| `main.tex` | Journal layout (Elsevier `elsarticle`, journal set to Information and Software Technology). The working document for the new version. |
| `main_lncs.tex` | Seminar layout (Springer LNCS). Reproduces the report of 28 March 2026. Keep it for reference. |
| `sections/00_abstract.tex` to `sections/05_conclusion.tex` | The text. Both main files read the same section files. |
| `references.bib` | The bibliography, 69 entries. |
| `figures/` | The 13 figures. |
| `NOTES_FOR_REVISION.md` | Typos, inconsistencies and bibliography problems found while rebuilding. |

## Compiling

pdfLaTeX with BibTeX.

- ShareLaTeX or Overleaf: upload the zip as a new project, then choose the main document in the menu (`main.tex` or `main_lncs.tex`). Compiler: pdfLaTeX.
- Locally: `latexmk -pdf main.tex` or `latexmk -pdf main_lncs.tex`.

`main_lncs.tex` needs `llncs.cls` and `splncs04.bst`, `main.tex` needs `elsarticle.cls`. All are part of TeX Live.

## How close the rebuilt source is to the report

`main_lncs.tex` was compiled with TeX Live 2023 and compared with the report PDF:

- Both have 33 pages with the same page breaks.
- All 71,766 characters of the report sit at the same position, in the same font, size and colour.
- All 212 links (citations, references to figures and tables, web addresses) have the same targets at the same places. This confirms every citation key and every `\ref`.
- 23 of the 33 pages are identical pixel by pixel at 100 dpi. On pages 14 to 23 the figures sit 1.5 pt further to the right than in the report, and nothing else differs. The report was compiled with TeX Live 2024, whose `hyperref` leaves a space beside each figure; the source is not the cause.

## What is original and what is reconstructed

- **Text:** taken from the PDF. Dashes and quotation marks are written the LaTeX way (`--`, `---`, two backticks, two apostrophes), which prints what the report shows.
- **Structure:** sections, run-in headings, lists and tables were inferred from the fonts, positions and spacing in the PDF. The character-level match confirms them.
- **Citation keys:** read from the link targets stored in the PDF, so they are the original keys.
- **Labels:** the `\label` names are new. The original ones cannot be recovered.
- **Preamble of `main_lncs.tex`:** inferred from the output: `llncs` with running heads, T1 font encoding, `graphicx`, `tabularx`, `cite`, `float` with all figures and tables placed "here", `hyperref`, and web addresses in blue roman type. The original preamble may have loaded more packages that left no trace.
- **Ties before citations:** three citations have `~\cite` because the report keeps them on the same line as the preceding word. All others have a normal space.
- **Blank lines before lists:** three lists are preceded by a blank line and the others are not. The vertical spacing of the report shows this.
- **Bibliography:** 64 entries are copied unchanged from `bibliography/references.bib`. Five entries were missing there and were rebuilt from the printed reference list, with the keys taken from the PDF: `chen2024relyllmagentsdraft`, `prucha2025llmagentsnewrpa`, `10.1109/IROS51168.2021.9635941`, `doi:10.34133/icomputing.0124` and `10.5555/3635637.3663074`. Four of them give the authors with initials only, as printed. They are at the end of the file and should be replaced by proper exports.

## Figures

| Figure | File in `figures/` | Origin |
|---|---|---|
| 1 | `fig01_research_types_by_year.pdf` | Taken out of the report PDF (page 14), vector graphic |
| 2 | `fig02_venues_and_venue_type.pdf` | Taken out of the report PDF (page 15), vector graphic |
| 3 | `fig03_automation_paradigms.pdf` | Taken out of the report PDF (page 16), vector graphic |
| 4 | `fig04_primary_challenges.pdf` | Taken out of the report PDF (page 16), vector graphic |
| 5 | `fig05_heatmap_challenges_neural_normalized.pdf` | `data_representation/RQ2/03_heatmap_challenges_neural_normalized.pdf` |
| 6 | `fig06_heatmap_challenges_symbolic_normalized.pdf` | `data_representation/RQ2/04_heatmap_challenges_symbolic_normalized.pdf` |
| 7 | `fig07_heatmap_neural_symbolic.pdf` | `data_representation/RQ3/00_heatmap_neural_symbolic.pdf` |
| 8 | `fig08_heatmap_challenge_agent_configuration_normalized.pdf` | `data_representation/RQ2/07_heatmap_challenge_agent_configuration_normalized.pdf` |
| 9 | `fig09_heatmap_neural_memory_absolute.pdf` | `data_representation/RQ3/06_heatmap_neural_memory_absolute.pdf` |
| 10 | `fig10_heatmap_challenges_memory_normalized.pdf` | `data_representation/RQ2/02_heatmap_challenges_memory_normalized.pdf` |
| 11 | `fig11_heatmap_challenges_correction_normalized.pdf` | `data_representation/RQ2/01_heatmap_challenges_correction_normalized.pdf` |
| 12 | `fig12_heatmap_challenges_compliance_absolute.pdf` | `data_representation/RQ2/05_heatmap_challenges_compliance_absolute.pdf` |
| 13 | `fig13_qa_venues_barchart.png` | `data_representation/QA/qa_venues_barchart.png` |

Figures 5 to 13 are identical to the repository files (checked against the figures inside the report).
Figures 1 to 4 have no file in the repository. They are spreadsheet charts (`Figure generation from Classification.xlsx`), so changing them means exporting them again from the spreadsheet.
All figures are included at the width the report uses: 0.8 of the text width, Figure 13 at 0.85.

## The journal layout (`main.tex`)

`main.tex` is a starting point, not a finished manuscript. Things that differ from the seminar layout or still need a decision:

- Authors, affiliation and e-mail addresses are those of the report. Affiliations, corresponding author and ORCID need updating.
- Figures and tables float instead of standing exactly where they are in the text.
- The run-in headings end with a full stop typed in the text ("Selection Criteria."). `elsarticle` adds its own, so some headings show two. Remove the typed full stops when the text moves to the journal layout for good.
- References are numbered in the order of citation instead of alphabetically.
- `\nocite{*}` lists all 69 entries, as the report does. Remove it to list only cited works.
- Run-in headings that contain square brackets are wrapped in an extra pair of braces (`\paragraph{{RQ2 [Challenges Addressed].}}`). `elsarticle` needs this; do not remove the braces.

## Keeping the source safe

TUM deletes ShareLaTeX projects 45 days after the owner's account ends, shared projects included. Keep a copy of this folder in the GitHub repository and update it after larger changes.
