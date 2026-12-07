# Report

Sections of the final report, in reading order. `outline.md` holds the cross-step conclusions and the
claim-to-evidence map that the sections were written from (it names figures by file, `fig1`-`fig7`).

| File | Section |
|---|---|
| `01_introduction.md` | Abstract and 1. Introduction (with the conventions for the step and D-nn tags) |
| `02_setup.md` | 2. Experimental setup |
| `03_implementation.md` | 3. Implementation |
| `04_results.md` | 4. Results (all seven figures) |
| `05_discussion.md` | 5. Discussion and conclusion |
| `06_limitations.md` | 6. Limitations and future work |
| `07_reproducibility.md` | 7. Reproducibility |
| `references.md` | the reference entries, cited in the sections as `[@key]` |

Build the single document (D-68):

```sh
.venv/bin/python scripts/build_report.py            # report.md, report.html, report.pdf
.venv/bin/python scripts/build_report.py --no-pdf   # without Chrome
```

The submitted version is in ACM two-column format (acmart `sigconf`, D-74), built from the same sections:

```sh
python3 scripts/build_report_acm.py            # report/acm/ (main.tex, references.bib, figures/), report/acm.zip,
                                               # and report/report_acm.pdf (needs Tectonic: brew install tectonic)
python3 scripts/build_report_acm.py --no-pdf   # the LaTeX folder and the zip only (compile on Overleaf)
```

`references.bib` holds the same entries as `references.md` in BibTeX; the script stops if their keys differ.
In the ACM version tables are numbered 1, 2, ... by LaTeX (Table 4.2 of the Markdown is a plain number there),
and every "Table", "Figure" and "Section" reference in the text becomes a LaTeX reference that follows it.

The script numbers citations in order of first use, appends the references, and stops if a citation,
decision (a D-nn with no entry in `decisions.md`), caption or image is missing or the
figures are not numbered in order of first mention. It warns about leftover placeholders such as `<commit>`.

Figures are numbered by first mention in the text, not by file name:

| Report | File | Source |
|---|---|---|
| Figure 1 | `fig6_fair_comparison` | step 13 (the headline comparison) |
| Figure 2 | `fig1_int8_speedup` | steps 04, 06 (default placement, before the fair baseline) |
| Figure 3 | `fig4_int8_kernels` | step 05 |
| Figure 4 | `fig5_roofline` | steps 06, 07 |
| Figure 5 | `fig2_numa_placement` | step 12 |
| Figure 6 | `fig3_perplexity` | step 11 |
| Figure 7 | `fig7_amdahl_e2e` | steps 20, 21 (GPT-2 end to end, Amdahl) |

The cold panels of Figures 1, 2, 4 and 5 use the default cold-cache protocol (Section 2.4); Table 4.2
(step 19) gives the cold speedups under other protocols, and Table 4.7 (step 20) with the layers run in turn.
