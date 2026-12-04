# AI-use log

Record every non-trivial piece of AI-generated code or text here (`AGENTS.md` §13): date, agent/tool, what was
produced, how it was verified, and `reviewed_by:` (a human fills this in). The README and report's AI-use statement
are built from this log. The humans must be able to explain every component.

| Date | Agent/tool | Produced | Verified by | reviewed_by |
|---|---|---|---|---|
| 2026-12-04 | Command Code | `analysis/s34_gaps.py`, `tests/test_s34_gaps.py`: H1 gap analysis (D07 selection, paired gap CIs, 2x2 grid, adjacent differences, verdict), `results/analysis/gaps.csv`, `gaps_grid.csv`, `gaps_translate_test.csv` | `uv run pytest tests/test_s34_gaps.py` (6 tests) and a real run reproducing the logged T1/T2/T3 top-1 values | |
| 2026-12-04 | Command Code | `analysis/a2_frequency.py`, `tests/test_a2_frequency.py`: A2 frequency terciles + cvfreq band, source/target vocabulary coverage, `a2_frequency_bins.csv`, `a2_oov_rates.csv`, frequency plot | 7 unit tests; real run reproduces the CV-band P@1 values in `docs/RESULTS.md` | |
| 2026-12-04 | Command Code | `analysis/a1_morphology.py`, `tests/test_a1_morphology.py`: A1 Stanza morphology buckets, inflected subset, ft-vs-w2v paired CI, spot-check export, `a1_morphology_bins.csv`, `a1_word_labels.csv`, `a1_ft_vs_w2v_inflected.csv` | 5 unit tests with a fake pipeline; real Stanza run over the common set | |
| 2026-12-04 | Command Code | `analysis/a4_vocab_layers.py`, `tests/test_a4_vocab_layers.py`: A4 Kaikki etymology classification, priority rules, coverage, `a4_vocab_layers.csv`, `docs/vocab_layer_rules.md`, spot-check export | 8 unit tests; real run over the common set | |
| 2026-12-04 | Command Code | `analysis/a5_entity_density.py`, `tests/test_a5_entity_density.py`: A5 Stanza English NER density bins, per-bin Acc@1/MRR, `a5_entity_density.csv` | 5 unit tests; real NER run over 2,009 FLORES sentences | |
| 2026-12-04 | Command Code | `analysis/a6_shuffling.py`, `tests/test_a6_shuffling.py`: A6 three-condition shuffling, bag-of-words zero-drop assertion, MT-reported-separately, `shuffle.csv`, plots | 8 unit tests (order invariance, exact-zero, determinism); real T2 run | |
| 2026-12-04 | Command Code | `analysis/a3_polysemy.py`, `tests/test_a3_polysemy.py`: A3 probe validation and scoring, draft-template generator, LaTeX table; never marks rows verified | 7 unit tests; validator rejects malformed probes | |
| 2026-12-04 | Command Code | `analysis/s41_hypotheses.py`: H1/H2a/H2b/H3 verdict table from the earlier analyses, drafts only | Real run assembling the existing analysis outputs | |
| 2026-12-04 | Command Code | `analysis/s43_failure_sample.py`, `tests/test_s43_failure_sample.py`: D07 failure sampling export, retrieved-text reconstruction from cached embeddings, shared overlap file | 5 unit tests; real run | |
| 2026-12-04 | Command Code | `analysis/a8_taxonomy.py`, `tests/test_a8_taxonomy.py`: Cohen's kappa, category counts, stacked-bar figure, exemplars; reports unlabelled rows honestly | 9 unit tests | |
| 2026-12-04 | Command Code | `analysis/a7_query_type.py`, `tests/test_a7_query_type.py`: A7 query-type and length buckets, `a7_query_type.csv` | 4 unit tests; real run | |
| 2026-12-04 | Command Code | `scripts/make_report_assets.py`, `tests/test_make_report_assets.py`: LaTeX tables + figure copy from `results/` into `report/assets/` | 6 unit tests; real asset generation | |
| 2026-12-04 | Command Code | `report/hi_en_retrieval_report.tex`: full report draft from the real numbers | Every table is `\input` from the generated assets; no hand-transcribed number | |
| 2026-12-04 | Command Code | README results/reproduce sections, `docs/CONTRIBUTIONS.md`, this log | Reviewed against `results.csv` and the analysis CSVs | |
| 2026-12-04 | Command Code | `docs/TUNING_FINDINGS.md`: consolidated X-series (tuning second-phase) findings, one row per checklist item with the measured number and decision | Every figure read from `results/analysis/x*.csv` / `x*.json` and `results/results.csv`; cross-checked the X3.3 held-out, X1.6 floor, X2.5 and X1.7 values against the source files | |
