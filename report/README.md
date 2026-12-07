# Report drafts

Sections of the final report, in reading order. Each file starts with a note on what to re-check
(numbers marked [check], citations marked [cite]). `outline.md` holds the cross-step conclusions and the
claim-to-evidence map that the sections were written from.

| File | Section |
|---|---|
| `01_introduction.md` | Abstract and 1. Introduction |
| `02_setup.md` | 2. Experimental setup |
| `03_implementation.md` | 3. Implementation |
| `04_results.md` | 4. Results (Figures 1-6 are in `../figures/`) |
| `05_discussion.md` | 5. Discussion and conclusion |
| `06_limitations.md` | 6. Limitations and future work |
| `07_reproducibility.md` | 7. Reproducibility |

Concatenate for a single file (for example to convert with pandoc):

```sh
cat 01_introduction.md 02_setup.md 03_implementation.md 04_results.md 05_discussion.md 06_limitations.md 07_reproducibility.md > report_full.md
```

Figure captions to write when pasting the figures in: fig1 INT8 speedup with default placement (steps 04, 06);
fig2 NUMA placement x decomposition (step 12); fig3 perplexity by recipe (step 11); fig4 kernels (step 05);
fig5 roofline (steps 06, 07); fig6 the fair comparison (step 13), which is the headline figure. The cold
panels of fig1, fig2, fig5 and fig6 use the default cold-cache protocol (Section 2.4); say so in their captions.
Table 4.2 (step 19) gives the cold speedups under the other protocols; fig6's turin cold decode is the high end.
