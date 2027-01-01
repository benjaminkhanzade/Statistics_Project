# Statistics Project: NACC UDS + MRI

This Path C course project asks how MoCA scores relate to bilateral entorhinal
volume and thickness among adults aged 65 or older in the supplied NACC subset.
See the [project card](PROJECT_CARD.md) for the question and variable definitions,
the [data guide](data/README.md) for provenance, and the
[course checklist](COURSE_CHECKLIST.md) for evidence against the handout.

| Phase | Report | Notebook | Results and figures | Submission ZIP |
| --- | --- | --- | --- | --- |
| 1 · Description | [PDF](reports/phase1.pdf) | [Notebook](notebooks/phase1_descriptive_analysis.ipynb) | [Results](reports/phase1/) · [Figures](figures/phase1/) | [ZIP](reports/phase1/phase1_submission.zip) |
| 2 · Probability | [PDF](reports/phase2.pdf) | [Notebook](notebooks/phase2_probability_analysis.ipynb) | [Results](reports/phase2/) · [Figures](figures/phase2/) | [ZIP](reports/phase2/phase2_submission.zip) |
| 3 · Inference | [PDF](reports/phase3.pdf) | [Notebook](notebooks/phase3_descriptive_analysis.ipynb) | [Results](reports/phase3/) · [Figures](figures/phase3/) | [ZIP](reports/phase3/phase3_submission.zip) |
| 4 · Regression and geometry | [PDF](reports/phase4.pdf) | [Notebook](notebooks/phase4_regression_geometry.ipynb) | [Results](reports/phase4/) · [Figures](figures/phase4/) | [ZIP](reports/phase4/phase4_submission.zip) |

The [combined submission ZIP](reports/phases_1_to_4_submission.zip) contains the
four reports, scripts, notebooks, guides, figures and results. Phase 5 is outside
this revision.

## Reproduce

Use Python 3.11 or 3.12. From the repository root, with the supplied CSVs in
`data/`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/phase1_analysis.py
python src/build_phase1_report.py
python src/phase2_analysis.py
python src/phase3_analysis.py
python src/phase4_analysis.py
python src/build_course_archive.py
```

The analysis scripts read the local extracts without modifying them. The PDFs
above are built with ReportLab. The optional [Phase 2 LaTeX source](reports/phase2.tex)
can also be compiled by running `pdflatex phase2.tex` twice from `reports/`.
For notebooks, select a Jupyter kernel with the project dependencies. **Run All**
in the Phase 4 notebook rebuilds the outputs using the same Python analysis and
then displays its tables and figures.

## Cohort and interpretation

Both participant files contain 1,237 unique IDs and link one-to-one by `NACCID`.
Of these, 864 are at least 65 years old. Phase-specific denominators depend on
the measurements used: Phase 2 has 856 valid MoCA–volume pairs; Phase 4 uses
855 complete records for model comparisons and 854 for the regional geometry.
The 62-node adjacency file describes regions, not participants.

Visit identifiers and dates, MRI scan dates, and the original missingness mask
are not supplied. The analyses cannot establish a baseline visit, UDS–MRI timing,
original missingness, causation, or representativeness of older adults in general.
The ZIPs exclude the raw CSVs and omit the identifiers in the Phase 4 influence
audit. Keep the unredacted Phase 4 results with the local study files.
