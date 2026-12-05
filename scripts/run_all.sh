#!/usr/bin/env bash
# Ordered reproduction of the full pipeline, from raw download to report assets.
# Run from the repository root. Long stages are meant to run under tmux and
# systemd-inhibit (AGENTS.md §4); this script is the canonical command order.
set -euo pipefail

echo "== 0. environment and tests =="
uv sync
uv run python scripts/check_env.py
uv run pytest

echo "== 1. data (S10-S13) =="
uv run python scripts/download_data.py
uv run python scripts/validate_data.py
uv run python scripts/preprocess_wiki.py

echo "== 2. T2 parallel sentence retrieval (S14-S17) =="
uv run python scripts/run_eval.py --task t2_flores --system labse
uv run python scripts/run_eval.py --task t2_flores --system me5
uv run python scripts/run_eval.py --task t2_flores --system muril
uv run python scripts/run_eval.py --task t2_flores --system bm25_mt --settings hi-en

echo "== 3. static vectors and T1 (S19-S26) =="
systemd-inhibit --what=idle:sleep:handle-lid-switch uv run python scripts/train_static.py --all
uv run python scripts/build_candidates.py
uv run python scripts/run_eval.py --task t2_flores --system w2v
uv run python scripts/run_eval.py --task t2_flores --system ft
uv run python scripts/run_eval.py --task t2_flores --system ft_ref
uv run python scripts/run_eval.py --task t2_flores --system w2v --ablation
for s in w2v ft ft_ref labse me5 muril; do
    uv run python scripts/run_eval.py --task t1_bli --system "$s"
done
uv run python scripts/run_eval.py --task t1_bli --system w2v --coverage-only
uv run python scripts/run_eval.py --task t1_bli --system w2v --cvfreq
for s in ft ft_ref labse me5 muril; do
    uv run python scripts/run_eval.py --task t1_bli --system "$s" --cvfreq
done

echo "== 4. T3 paragraph retrieval (S27-S31) =="
uv run python scripts/build_t3_pool.py
uv run python scripts/run_eval.py --task t3_xquad --system bm25 --settings en-en hi-hi
uv run python scripts/run_eval.py --task t3_xquad --system bm25_mt --settings hi-en
for s in labse me5 muril w2v ft ft_ref; do
    uv run python scripts/run_eval.py --task t3_xquad --system "$s"
done
uv run python scripts/run_eval.py --task t3_xquad --system w2v --settings hi-en --ablation

echo "== 5. T3b MIRACL-hi, monolingual Hindi (optional) =="
uv run python scripts/download_data.py --groups miracl --skip-models
for s in bm25 labse me5 muril w2v ft; do
    uv run python scripts/run_eval.py --task t3b_miracl --system "$s"
done

echo "== 6. linguistic analyses and hypotheses (S34-S45) =="
uv run python analysis/s34_gaps.py
uv run python analysis/a2_frequency.py
uv run python analysis/a1_morphology.py
uv run python analysis/a4_vocab_layers.py
uv run python analysis/a5_entity_density.py
uv run python analysis/a6_shuffling.py --tasks t2_flores t3_xquad
uv run python analysis/a7_query_type.py
# S40 probe: a3 validates and scores the verified rows (D61).
uv run python analysis/a3_polysemy.py
uv run python analysis/s41_hypotheses.py
# S43 samples failures; S44 prepares and (in this project) applies AI labels; S45 aggregates.
uv run python analysis/s43_failure_sample.py
uv run python analysis/s44_taxonomy_prep.py
uv run python analysis/s44_apply_labels.py
uv run python analysis/taxonomy/validate_labels.py
uv run python analysis/a8_taxonomy.py

echo "== 7. tables and report assets (S46) =="
uv run python scripts/make_table.py --task t1_bli --settings hi-en en-hi hi-en_cvfreq --metrics P@1 P@5
uv run python scripts/make_table.py --task t2_flores
uv run python scripts/make_table.py --task t3_xquad
uv run python scripts/make_report_assets.py

echo "== done. Human-only steps remain: S40 verification, S44 labelling, report sign-off. =="
