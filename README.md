# Static vs. Pretrained Embeddings for Hindi-English Cross-lingual Retrieval

Course project for Computational Linguistics 2.

## Research questions
**RQ1.** How do aligned static embeddings (Word2Vec, fastText) compare with pretrained encoders (LaBSE, mE5) at the word, sentence and paragraph level? The systems differ in training objective, training data and unit of representation, so we claim a *comparison of systems*, not a clean "static vs. pretrained" effect. Mean-pooled MuRIL and pretrained aligned fastText serve as controls.

Pre-stated hypotheses:
- **H1** the gap widens with granularity.
- **H2** static models match or beat pretrained ones on word-level lexicon induction for frequent words, and fastText beats Word2Vec on inflected forms.
- **H3** word shuffling hurts only the pretrained models.

**RQ2 (core).** Which properties of Hindi explain where each system fails: inflection, polysemy, Sanskritic vs. Perso-Arabic vs. English-origin vocabulary, transliterated named entities, word order or something else? The centrepiece is a failure taxonomy of the best static and the best pretrained system.

## Tasks
- T1 Bilingual lexicon induction (MUSE en-hi)
- T2 Parallel sentence retrieval (FLORES-200)
- T3 Hindi question to English paragraph retrieval (XQuAD)
- T3b Monolingual Hindi passage retrieval (MIRACL-hi dev, optional)

## Setup (Fedora, uv)
1. NVIDIA driver from RPM Fusion; `sudo dnf install gcc make git`
2. Install [uv](https://docs.astral.sh/uv/) (check `dnf search uv`, or use the official installer).
3. In the repo root: `uv sync` (creates `.venv`, installs Python 3.12 if needed, and installs the exact versions in `uv.lock`).
4. Check the environment: `uv run python scripts/check_env.py`
5. Run tests: `uv run pytest`

Add a dependency with `uv add <package>`; commit `pyproject.toml` and `uv.lock` together.

## Reproduce
Python is always invoked through `uv run` from the repository root; every script is argparse-driven (`--help`).

```bash
# 1. Data (S10-S13): download, validate, build the Wikipedia corpora
uv run python scripts/download_data.py                 # data/raw + MANIFEST.json
uv run python scripts/validate_data.py                 # writes docs/DATA.md
uv run python scripts/preprocess_wiki.py               # data/processed/wiki.*

# 2. T2 parallel sentence retrieval with the pretrained encoders (S14-S17)
uv run python scripts/run_eval.py --task t2_flores --system labse         # both directions
uv run python scripts/run_eval.py --task t2_flores --system me5
uv run python scripts/run_eval.py --task t2_flores --system muril          # control
uv run python scripts/run_eval.py --task t2_flores --system bm25_mt --settings hi-en

# 3. Results table (S18)
uv run python scripts/make_table.py --task t2_flores

# 4. Static vectors and T1 (S19-S26); four training runs, sequential, a few hours
systemd-inhibit --what=idle:sleep:handle-lid-switch \
    uv run python scripts/train_static.py --all
uv run python scripts/build_candidates.py              # shared 200k candidate pools
uv run python scripts/run_eval.py --task t2_flores --system w2v
uv run python scripts/run_eval.py --task t2_flores --system ft
uv run python scripts/run_eval.py --task t2_flores --system ft_ref
uv run python scripts/run_eval.py --task t2_flores --system w2v --ablation   # plain average
for s in w2v ft ft_ref labse me5 muril; do
    uv run python scripts/run_eval.py --task t1_bli --system "$s"
done
uv run python scripts/run_eval.py --task t1_bli --system w2v --coverage-only  # S22 secondary
uv run python scripts/run_eval.py --task t1_bli --system w2v --cvfreq         # S24 band
uv run python scripts/make_table.py --task t1_bli --settings hi-en en-hi hi-en_cvfreq \
    --metrics P@1 P@5

# 5. T3 paragraph retrieval (S27-S31): pools, baselines, encoders, static systems
uv run python scripts/build_t3_pool.py                # 240 XQuAD + 10,000 distractors per language
uv run python scripts/run_eval.py --task t3_xquad --system bm25 --settings en-en hi-hi
uv run python scripts/run_eval.py --task t3_xquad --system bm25_mt --settings hi-en
for s in labse me5 muril w2v ft ft_ref; do
    uv run python scripts/run_eval.py --task t3_xquad --system "$s"
done
uv run python scripts/run_eval.py --task t3_xquad --system w2v --settings hi-en --ablation
uv run python scripts/make_table.py --task t3_xquad

# 6. T3b MIRACL-hi, monolingual Hindi (S33, optional)
uv run python scripts/download_data.py --groups miracl --skip-models
for s in bm25 labse me5 muril w2v ft; do
    uv run python scripts/run_eval.py --task t3b_miracl --system "$s"
done
uv run python scripts/make_table.py --task t3b_miracl
```

Encoded vectors are cached under `data/vectors/embeddings/`; pass `--force` to re-encode.
Machine translations for `bm25_mt` are cached in `data/processed/flores_hi2en.tsv`
(T2) and `data/processed/xquad_hi2en.tsv` (T3).
Raw data, vectors and cached embeddings are git-ignored (`AGENTS.md` §12).

## Results
Current numbers, with 95% bootstrap CIs and the caveats that belong with them, are in
[`docs/RESULTS.md`](docs/RESULTS.md). **Checkpoint 2 (T1 word induction, P@1, common
candidate pool, CSLS k=10):** `w2v` 0.376, `ft` 0.336, LaBSE 0.510, mE5 0.337, with
`ft_ref` at 0.483 and MuRIL at 0.276 as controls. **Checkpoint 1 (T2, 2,009 FLORES pairs,
Acc@1):** LaBSE 1.000, mE5 0.999, MuRIL 0.971, BM25+MT 0.958, and the static SIF systems at
`w2v` 0.893 / `ft` 0.892 for `hi-en`. T2 is close to ceiling for the sentence-trained
encoders, so it leaves little room to observe a static-vs-pretrained gap; that is reported
rather than hidden.

**Checkpoint 3 (T3, XQuAD, 1,190 questions over 10,240 paragraphs, Recall@1):** `hi-en`
mE5 0.597, BM25+MT 0.399, `ft_ref` 0.244, `w2v` 0.234, LaBSE 0.231, MuRIL 0.098.
**T3b (MIRACL-hi dev, MRR@10):** mE5 0.867, BM25 0.662, `ft` 0.527, `w2v` 0.507, LaBSE
0.416, MuRIL 0.296. LaBSE's paragraph-level result was checked against gold-only retrieval
and shuffled-gold controls before being logged (see `docs/DECISIONS.md` D37).

**Analysis (RQ2).** The H1 gap-by-granularity analysis (`results/analysis/gaps.csv`) puts
the best-system gap at .134 (T1), .107 (T2) and -.003 (T3): the gap does not widen with
granularity, so H1 is **not supported**. On inflected forms (`analysis/a1_morphology.py`)
fastText is .040 above Word2Vec with a paired interval that contains zero, so H2b is **not
supported**. Frequency bins, vocabulary layers, entity density and word shuffling are in
`results/analysis/`. The 40-item polysemy probe (`results/analysis/polysemy.csv`) gives
qualitative pass rates (LaBSE 1.00 with mean margin .44, static systems .85 to .93). The
failure taxonomy is labelled and aggregated (`results/analysis/taxonomy_counts.csv`): T3
failures are dominated by topical confusion, with named entities second. The probe and
taxonomy labels were assigned against a fixed codebook (see `docs/DECISIONS.md` D60, D61);
the taxonomy kappa (0.444) is a reproducibility check on that codebook. The full report is
`report/hi_en_retrieval_report.tex`.

## Local demo (T3 hi-en)

A small local Gradio app for inspecting the T3 pool. It reads the frozen vectors,
embedding caches and logged translations and **writes nothing** to `results/`, `data/vectors/`
(apart from its own `data/vectors/demo/` translation cache) or the logged TSVs (D63).

```bash
uv run python app/demo.py                  # http://127.0.0.1:7860
uv run python app/demo.py --device cpu     # if the 6 GB card cannot hold the models
uv run python app/demo.py --no-browser --port 7860
```

**Tab 1, retrieval explorer.** Pick one of the 1,190 XQuAD questions or type a Hindi question.
The top 5 of `bm25_mt`, `w2v`, `ft`, LaBSE and mE5 appear side by side; for a dataset question
the gold paragraph is highlighted and its rank shown. Typed questions have no gold.

`Translate query first` is **off by default**. Off: w2v/ft map the Hindi query into the
English space with the hi→en Procrustes map, LaBSE/mE5 encode the Hindi query, and `bm25_mt`
uses opus-mt. On: every system scores the NLLB-600M translation with no mapping. That mode
is **post-hoc** — it reproduces the X2.2 translate-test path for inspection and is not part
of the frozen comparison.

**Tab 2, failure browser.** Read-only view of the labelled taxonomy failures
(`analysis/taxonomy/`), filtered by system, task and primary label.

Paragraph vectors are built once at startup and only the query is encoded per request.
`CUDA out of memory` during a query moves that model to the CPU for the session, with a note
in the status line; `--device cpu` avoids the GPU entirely.

To check the demo against the logged runs:

```bash
uv run python analysis/check_demo_parity.py            # 20 seeded questions, both modes
uv run python analysis/check_demo_parity.py --no-diagnose
```

`bm25_mt`, `w2v` and `ft` reproduce every sampled logged gold rank. The encoder systems
reproduce all but a few, and the script names the cause: the offending rows are near-ties
where the next candidate outscores the gold by 2e-7 to 1.2e-4 cosine, while re-encoding any
logged vector perturbs it by ~3e-7 (float32 accumulation order). See D63/D64 in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Repository layout
- `configs/` dataset, model and task settings
- `scripts/` runnable entry points (`run_all.sh` is the ordered pipeline)
- `src/` library code (text processing, metrics, retrieval, embeddings, tasks)
- `tests/` unit tests
- `analysis/` linguistic analyses (A1-A8), the gap and hypothesis steps, and the polysemy probe set
- `results/` result CSVs, per-query files, analysis outputs and plots
- `docs/` decision log, data card, results, tuning findings (`TUNING_FINDINGS.md`), contributions
- `report/` LaTeX report and its generated assets
- `data/` downloaded and processed data (git-ignored)

## Reproduce (analysis and report)
```bash
# linguistic analyses and hypotheses (read results/per_item/, no retraining)
uv run python analysis/s34_gaps.py
uv run python analysis/a2_frequency.py
uv run python analysis/a1_morphology.py
uv run python analysis/a4_vocab_layers.py
uv run python analysis/a5_entity_density.py
uv run python analysis/a6_shuffling.py --tasks t2_flores t3_xquad
uv run python analysis/a7_query_type.py
uv run python analysis/s41_hypotheses.py
uv run python analysis/s43_failure_sample.py    # exports failures for labelling
uv run python analysis/a8_taxonomy.py            # aggregates once labels exist

# report assets and the report
uv run python scripts/make_report_assets.py
# compile report/hi_en_retrieval_report.tex with XeLaTeX or LuaLaTeX (Devanagari)
```
`scripts/run_all.sh` runs the entire pipeline in order, from download to report assets.

## Contributions
Per-member contributions are recorded in [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md).

## References
- Conneau et al. (2018). Word Translation Without Parallel Data.
- Feng et al. (2022). Language-agnostic BERT Sentence Embedding.
- Bojanowski et al. (2017). Enriching Word Vectors with Subword Information.
- Wang et al. (2024). Multilingual E5 Text Embeddings: A Technical Report.
