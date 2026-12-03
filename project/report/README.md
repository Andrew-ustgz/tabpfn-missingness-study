# TabPFN English Report

`TabPFN_Report.pdf` is the complete 14-page English project report. `TabPFN_Report.md` is the editable text with LaTeX equations; `TabPFN_Report.html` is an alternative readable version with equation images. Open HTML from this folder so its relative asset links resolve.

The report contains six numbered equations, five experimental figures, seven tables, and 12 references. It distinguishes the eight-dataset benchmark, development experiments, and four additional validation datasets. Threshold tuning, context ensembles, and preprocessing selection are separate experimental branches. No combined-method result is asserted.

`assets/` contains figure PNGs, the corresponding vector PDFs, and equation PNG/SVG files. `equations.tex` preserves the mathematical source. `tables/` contains the numerical source summaries, paired effects, all 30 benchmark tests, and six additional-dataset tests. Gains are in percentage points; SD describes five repeated holdouts. Holm correction uses a family of 30 benchmark comparisons and a separate exploratory family of six additional-dataset comparisons.

The writing workflow used K-Dense's scientific-writing skill version 2.1, read from its public GitHub repository on 3 December 2026: https://github.com/K-Dense-AI/claude-scientific-writer/blob/main/.claude/skills/scientific-writing/SKILL.md. Its bibliographic reference is included as reference 12 and its exact GitHub blob SHA is recorded in `provenance.json`. The original skill text is retained locally under `research_notes/`; the distribution package records the link and hash rather than redistributing the skill.

`provenance.json` identifies source files by SHA-256 and records the report hash. `verification/checks.json` records the independent recalculation of all 36 exact tests and the layout review. The report is a working draft for author review. Automated checks do not represent a completed human scientific or authorship review.

To rebuild in the original project workspace, run `python project/report/build_report.py`. This requires the original `project/results/`, data manifests, poster assets, `analyze_significance.py`, Python packages NumPy, pandas, matplotlib, Pillow, PyMuPDF and lxml, Pandoc, and the Windows Times fonts. The distribution package supports reading and editing; it does not bundle all original raw datasets, model checkpoints, or experiment software environments.
