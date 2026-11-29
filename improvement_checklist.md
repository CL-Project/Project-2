# Improvement checklist: Hindi–English retrieval

Written 21 Nov 2026 against `CL-Project/Project-2` (commit `21efd94`), your mid-submission report, and your hardware (RTX 4050 with 6 GB VRAM, 16 CPU cores, 16 GB RAM). It replaces `improvement_plan.md`. Work top to bottom. Each item says what to do, where in the repo, and what "done" looks like. No time estimates, as you asked.

IDs: `X` = items in this file, `S` = steps in your `PLAN.md`, `D` = entries in `docs/DECISIONS.md`.

I read the code, configs, decision log and results ledger; I did not run anything. Every number below is an existing row from your report or `docs/RESULTS.md`.

---

## What reading the repo changed

1. **`ft_ref` is not a clean "more data" control.** The fastText page says the aligned vectors use RCSLS, while your `ft` uses Procrustes on 37M tokens. So `ft_ref` beats `ft` for at least three reasons mixed together: data, training setup and alignment method. Section 6 of the report and `docs/RESULTS.md` call it a corpus-size effect. That is not established (X1.5).
2. **Your decision log already rules on tuning.** D10 says FLORES, XQuAD and MIRACL are evaluation-only, and D40 froze experiments. Static training hyperparameters chosen by MUSE-train cross-validation are allowed as written (D10, S19). SIF, BM25, fusion and MT selection are not, so they need an explicit amendment (X0.3).
3. **Several tools will silently do the wrong thing** if used as-is: retraining into the default folder, reusing the MT cache for a different model, and adding a column to `results.csv`. Each is handled inside the items below.
4. **S34–S49 in `PLAN.md` are all still open.** That includes the never-cut items (gap analysis, shuffling, failure taxonomy, report). Anything that changes the numbers must come before them, so Tier 5 is last on purpose.

---

## Ground rules (apply to every item)

- **Three tracks, kept in the system id, not a new column.** `append_result` rejects unknown columns and `_ensure_header` rejects a changed header, so don't add `track` to `RESULT_COLUMNS`. Instead add a `--tag` to `scripts/run_eval.py` that is appended to the system id (for example `w2v-t1`, `me5-rrf`) and put `track=tuned config=<hash>` in `notes`. Per-item files are named `<task>__<system>__<setting>.csv`, so tagged runs get their own files automatically.
  - `frozen`: the mid-point rows, never modified.
  - `tuned`: same system, settings chosen on development data.
  - `extended`: new components or a different system class. Separate tables. Never eligible under the D07 selection rule.
- **What to tune on:**

| Knob | Tune on | Report on | Needs a D-entry? |
|---|---|---|---|
| Static training hyperparameters, mapping, CSLS k | MUSE-train 5-fold CV (S24, `--cvfreq`) | MUSE test | No (D10 allows it) |
| SIF `a` and components (static only) | FLORES **dev** rows (ids start `dev:`) | FLORES **devtest** rows (ids start `devtest:`) | Yes |
| BM25 parameters, fusion weights, rerank depth | 2-fold cross-fit by paragraph id (T3) or query id (T3b) | Pooled out-of-fold scores | Yes |
| MT model choice | FLORES dev, chrF++ vs the English reference | XQuAD questions, diagnostic only | Yes |

  Cross-fit means: tune on half A and score half B, then swap, then pool. Every query is scored by settings that never saw it.
- **Parity.** Whatever inference-time help one family gets, the other gets too: translate-test, chunking, BM25 hybrid, CSLS k, pooling/SIF settings. Training-time tuning is only for the static family because you train it. Say that openly in the report.
- **Effect-size floor.** A tuning gain only counts if it exceeds the seed-to-seed spread from X1.6.
- **Gap analysis.** Apply the D07 rule to the frozen rows only. Additionally report all four pairings {w2v, ft} × {LaBSE, mE5} with paired intervals, because your own numbers show the T3 gap is −0.003 against LaBSE and 0.362 against mE5.

---

## Tier 0: protect what you have

- [x] **X0.1 Confirm the GPU works.** Run `uv run python scripts/check_env.py`; it must print `CUDA available: True`. The decision log (B1, 2026-11-18) recorded CUDA as unavailable and described the card as an RTX 4060 Max-Q from `lspci`, and nothing later records a fix. If it is still CPU-only, X2.1, X2.5 and the static items are fine, but X4.1 and X4.2 are not realistic. I plan around 6 GB VRAM. **Done: `CUDA available: True`, RTX 4050 Laptop 6141 MiB driver 620.73.04. B1 recorded as resolved; `AGENTS.md` §4 was right and `lspci` was misread.**
- [x] **X0.2 Back up the frozen artefacts, then tag.** Copy `data/vectors/static/`, `data/vectors/embeddings/`, `data/processed/` (especially `candidates_*.txt`, `flores_hi2en.tsv`, `xquad_hi2en.tsv`, `t3_pool_*.jsonl`) and `results/` somewhere safe. Create the `experiments-frozen` tag from S32 if it doesn't exist locally (my shallow clone showed no tags). Reason: `static.train` skips when the model file exists without comparing parameters, `--force` overwrites in place, and your own log notes the vectors went missing once before. **Done: `~/project2-artefacts-backup-2026-11-28` (reflinked, zero extra disk, 84 vector files checksummed with `SHA256SUMS`); annotated tag `experiments-frozen` on `21efd94`.**
- [x] **X0.3 Open the second phase in the decision log.** Add D41–D46 (drafts at the end of this file). Also fix `report/DECISIONS.md`, which is a stale copy holding only D01–D10; keep `docs/DECISIONS.md` as the single source of truth. **Done: D41–D46 present; `report/DECISIONS.md` removed and the removal recorded.**
- [x] **X0.4 Small plumbing used by later items.**
  - `--static-root PATH` on `scripts/train_static.py` and `scripts/run_eval.py`. `static.train` and `static.load` already take `static_root`; neither CLI exposes it, and `run_eval.static_vectors` always loads the default root.
  - `--tag NAME` on `run_eval.py`, as described under Ground rules.
  - Done when: a run with `--static-root` and `--tag` writes its own per-item files and never touches `data/vectors/static/` or the frozen rows. **Done, plus `--track`; accepted with a real T1 run (frozen `results.csv` sha256 unchanged, namespaced CSLS cache). It caught two cache-collision bugs that are now fixed and tested; see the decision log. Also found that the frozen T1/T2 static rows predate the 2026-11-20 vector rebuild and do not reproduce (D09), which the second-phase deltas must account for.**

---

## Tier 1: free diagnostics (no retraining, each decides what to do next)

- [x] **X1.1 Oracle and Recall@k from the existing per-item files.** `results/per_item/*.csv` stores `rank_of_best_gold` for every system, so Recall@k for any k, and the per-query minimum rank across systems, need no re-run. For T3 `hi-en` and T3b, compute the oracle over {mE5, BM25+MT, LaBSE, w2v, ft}. That is the ceiling for fusion. Recall@20 and Recall@50 of the best first stage cap any reranker (X4.1).
  - Note: fusion itself (X2.4) cannot be simulated from these files, since they hold only the best-gold rank, not full score matrices.
  **Done: `analysis/x11_oracle_recall.py` → `results/analysis/x11_oracle_recall.{csv,md}`. T3 hi-en oracle R@1 .744 vs mE5 .597 (so fusion has ~.15 of headroom at 1); mE5 R@20 .866 / R@50 .924 caps a reranker over mE5. T3b oracle R@1 .900 vs mE5 .797. MIRACL T3b oracle R@10 .997, so nothing left to gain there. Numbers reproduce `results.csv` exactly. "Wins" counts strict wins, with ties reported separately (T3 51% of queries are ties between the five systems).**
- [x] **X1.2 Cluster bootstrap for T3.** Your report resamples questions, but 1,190 questions share 240 gold paragraphs (about five each), so the intervals are probably too narrow. Add `cluster_bootstrap_ci` and a paired version to `src/metrics.py` with tests in `tests/test_metrics.py`; the cluster id is the gold `xq-NNN` id in `gold_ids`. Recompute every T3 interval and report both versions. Done when the T3 tables show the paragraph-level intervals and the report says which unit was resampled. **Done: `cluster_bootstrap_ci` + `paired_cluster_bootstrap_diff` + 13 tests. The prediction was right: the median T3 interval is **1.42x wider** (max 1.88x) and mE5 hi-en Recall@1 moves from [.568,.624] to [.547,.643]. T3b is unchanged (ratio 0.99) because its gold passages are nearly unique, which is the correct behaviour, not a fallback. `analysis/x12_cluster_ci.py` recomputes from per-item files without re-running retrieval; all 99 point estimates are byte-identical to the logged ones and all 99 question-level CIs reproduce exactly, so the backfill cannot have changed a number. Logged under setting suffix `_cicluster`.**
- [x] **X1.3 Length control.** Recall@1 by gold-paragraph length bucket, and by gold-versus-distractor length bucket, from the per-item files plus `data/processed/t3_pool_{hi,en}.jsonl`. D33 says gold paragraphs are longer than distractors (mean 141 versus 92 tokens in Hindi); this measures how much of T3 that explains. **Done: `analysis/x13_length_control.py` → `results/analysis/x13_length_control.csv`, `x13_length_only_baseline.csv`, `x13_crosslingual_by_bucket.csv`. Two controls settle it. (a) Ranking all 10,240 candidates by length alone gives R@1 = 0.0084 longest-first and 0.0101 shortest-first against a chance of 0.0001 (median gold rank ~2,200), i.e. ~80x chance but nowhere near the systems; the D33 mismatch does **not** leak the answer, so length stays a caveat. (b) The cross-lingual penalty (en-en minus hi-en) persists in **every** length bucket for mE5 (.29-.38), LaBSE (.18-.32), w2v (.15-.41) and ft (.16-.51), so length cannot explain it. Caveat worth reporting: the length curve is non-monotone and largest for the *shortest* gold paragraphs (mE5 hi-en .602 in [25,75) vs .512 in [250,+); LaBSE .496 vs .049), which points at long-paragraph pooling/truncation rather than a monotone "long documents are harder" story.**
- [x] **X1.4 Translation audit.** Score `data/processed/xquad_hi2en.tsv` against the English XQuAD questions with chrF++ (add `sacrebleu`, which `PLAN.md` S17 lists as optional). Take the queries where `bm25_mt` ranks gold beyond 500 (the report says 14.5%, about 170 queries) and label each: untranslated Devanagari, repetition or hallucination, truncation, mangled named entity, wrong sense, other. Also compute chrF++ for opus-mt on `flores_hi2en.tsv`, which becomes the baseline for X2.1. These labels also seed the failure taxonomy (S43–S45). **Done: `sacrebleu==2.6.0` added; `analysis/x14_translation_audit.py` → `x14_chrf_*.csv`, `x14_t3_translations_labeled.csv`, `x14_translation_summary.json`. chrF++ is **47.90** on XQuAD questions and **44.36** on FLORES (median 46.4 / 43.6, p10 27.3 / 29.6). These are the X2.1 baselines. The 14.5% figure reproduces exactly (172 of 1,190). Failures do have worse translations (mean chrF++ 37.5 vs 49.4), but the bad ones are not mostly mechanical. Deterministic rules find **no untranslated Devanagari, no empties, no truncation, no number loss beyond 3**, and only **41/172 (24%) are `sense_shift`** (lowest lexical overlap: "कानून शुरू करने का एकाधिकार" → "Who has the authority to start the law?" vs "Which entity has a monopoly on initiating legislation?"; and a hallucination, "स्पेक्ट्रोफोटोमेट्रिक बैंड्स…" → "In view of this, it is not surprising that many of the…"). The remaining **128 need human reading**, which is reported rather than guessed. Note: the cache holds 1,183 rows for 1,190 questions because it is keyed by source text; 7 Hindi texts repeat, and 2 of them have *different* English references (Ctenophores/Ctenophora, Bingen-Bonn), so an identical translation scores well against one and badly against the other. That is a reference-variance effect, not an MT error.**
- [x] **X1.5 Decompose the `ft_ref` advantage.**
  - Download the *unaligned* fastText wiki vectors (`wiki.hi.vec`, `wiki.en.vec`; they are not in `configs/data.yaml` or `scripts/download_data.py` yet, so add them next to the aligned ones). Fit our own Procrustes on them with the existing `src/embeddings/align.py` and score T1 on the same shared pools.
  - Read it as: raw-wiki + Procrustes versus your `ft` isolates data and training setup; raw-wiki + Procrustes versus `ft_ref` isolates the alignment method.
  - `ft_cc` is already specified in `PLAN.md` S22 but is not implemented: `run_eval.py` has no `ft_cc` in `STATIC_SYSTEMS`. Implementing it is optional once the raw-wiki variant exists.
  - **Separate check:** the fastText page names RCSLS but does not say what supervision was used, and I could not confirm it. If the released alignment was fitted on MUSE train-dictionary words, the `ft_ref` cell in `hi-en_cvfreq` (.726) is not held-out, and the sentence "no mapping ever saw the word it is scoring" is false for that row. Check the fastText alignment README on your machine; until then footnote that cell or leave it out of the frequency argument. **Done: `analysis/x15_decompose_ft_ref.py` → `results/analysis/x15_ft_ref_decomposition.csv`, `x15_seed_leakage.json`. Added `fasttext_pretrained.unaligned` to `configs/data.yaml` and `download_head()` to `scripts/download_data.py`, which fetches only the 200k-vector head and rewrites the header (curling the whole file would have cost 7 GB for 0.9 GB of use). On T1 hi-en with frozen pools: `ft` .3299, wiki+our-Procrustes .4540, `ft_ref` .4829. Paired: **data/training +.1241** [.097,.151] is **81% of the total gap**; **alignment method -.0288** [-.049,-.0075], so RCSLS is worth .029 to `ft_ref`. The report's "corpus size" attribution is not supported and must become "data and training setup"; size is still confounded with the rest until X3.6. **Leakage check settled the open question**: raw cosine top-1 on the MUSE *train* dictionary is .373 but .545 on the held-out *test* dictionary, i.e. test scores higher, the opposite of leakage, so the `cvfreq` cell is held out w.r.t. MUSE. What the released alignment was fitted on remains unverified (no README ships with the vectors).**
- [x] **X1.6 Seed variance (D09 promised it; the report says it is not yet quantified).** Retrain w2v and ft with seeds 43–45 at the frozen config, each into its own `--static-root`. Evaluate T1 `hi-en` and T3 `hi-en`. Report the spread. This sets the smallest gain you are allowed to call real. **Done.** `train_static.py` gained `--seed` (it used to hard-code the config's 42, so every "other seed" would have trained the same model) and the summary sidecar now echoes every gensim parameter plus a `config_hash`. `analysis/x16_train_seeds.sh` trained 12 models into `~/x16-seed-{43,44,45}`; `analysis/x16_seed_variance.py` scores T1 `hi-en` and T3 `hi-en` per seed → `results/analysis/x16_seed_variance.{csv,json}`. **Effect-size floor = 0.018** (max spread, `ft` T1 P@5); sd is 0.002-0.009, so a tuned gain must beat ~0.02 at T1 and ~0.01 at T3. Spread at P@1/MRR: w2v T1 0.004, ft T1 0.006, w2v T3 0.013, ft T3 0.006. Also: the frozen seed-42 rows sit +0.013 (w2v T1) and +0.003 (ft T1) above the seeds-43-45 mean, i.e. **inside this noise**, which is the measured answer to the reproducibility worry raised in X0.4 rather than a separate defect. Each root was trimmed of its 9 GB of n-gram tables right after training (evaluation loads the exported `*.vocab.kv`, D26), which is what let three roots fit in the 22 GB free.**
- [x] **X1.7 T3b overlap check.** `src/tasks/miracl.py` samples the pool from the full MIRACL-hi corpus with no filtering against your static `train` shard (I searched it: no shard or overlap logic). Compute the 8-token-shingle overlap of the 20,734 pool passages, and of the 734 relevant ones, with `data/processed/wiki.hi.sent.txt`. If it is material, either footnote it or retrain the finalist static vectors with those articles removed (your shards are assigned by title hash, so removal is by title). The pretrained encoders also saw Wikipedia, so state it in Limitations either way. **Done: `analysis/x17_t3b_overlap.py` → `results/analysis/x17_t3b_overlap.json`; D46 filled. It is material: **81.0%** of pool passages and **90.6% of the 734 relevant ones** share an 8-token shingle with the training text. The control is what makes that interpretable: held-out `distractor`-shard paragraphs score **24.0%** on the same rule, so the MIRACL figure is contamination, not shared phrasing. Worst in the relevant set, which is where it hurts. Handled by footnote plus Limits, not retraining: removal is by title, every system loses a different amount, and T3b is optional, while T3's own pool comes from the disjoint `distractor` shard and is unaffected. X1.5's decomposition adds no new contamination to this (the released files are a fixed artefact, not our corpus).**

---

## Tier 2: biggest expected gains on T3 (both families)

Reference points from your own tables: BM25+MT cannot exceed the BM25 en–en row (.835), and translate-test cannot take mE5 past its en–en row (.913).

- [x] **X2.1 Better query translation.**
  - Candidates: NLLB-200 distilled (600M, then 1.3B) first; IndicTrans2 Indic→English second. Both fit in 6 GB in fp16. Check licences and loading details on the model cards.
  - Where: `src/mt.py` loads any model with `AutoModelForSeq2SeqLM`, but NLLB needs the source language set and a forced English start token, and IndicTrans2 needs `trust_remote_code` plus its own preprocessing, so both need code. `configs/models.yaml` has a single `baselines.mt` block.
  - **The cache is keyed by input text only, not by model.** Use a new cache file per model (for example `data/processed/xquad_hi2en.nllb600m.tsv`); never point a new model at `xquad_hi2en.tsv`.
  - Pick the model by chrF++ on FLORES **dev** only (FLORES is NLLB's own benchmark, so treat it as optimistic and use it just to choose). Use beam 4–5 and a repetition guard if X1.4 shows degenerate outputs.
  - Done when: `bm25_mt` re-run with the new translations as a tuned row, with the gap to .835 stated. **Done with NLLB-200-distilled-600M. FLORES dev chrF++ 63.18 vs opus 44.93 (+18.25, selected on dev per D42), devtest 62.44 vs 43.82 (+18.62), XQuAD 66.31 vs 47.90 (+18.41); only 2.5% of XQuAD translations are identical to opus's. T3 `hi-en` `bm25_mt-nllb`: Recall@1 **0.703** (was 0.399, +.304), Recall@5 0.834, MRR 0.763 — far above the 0.018 floor, and now above mE5's 0.597 with a purely lexical retriever. Gap to the BM25 en-en ceiling (.835): **0.132 at Recall@1**. `src/mt.py` gained three families with per-model settings, a forced `eng_Latn` start for NLLB that *raises* if the token is missing, and `variant_cache_path`, which gives each model its own cache and **refuses** the baseline's file. `run_eval.py --mt-model` added; 13 tests in `tests/test_mt_models.py`. Licences verified on the cards: NLLB is **cc-by-nc-4.0** (fine here, must be a limitation in the report), IndicTrans2 is mit but **gated** so it needs a human, and neither the 1.3B nor IndicTrans2 is needed for this result.**
  - **Measured baseline (X1.4): opus-mt is chrF++ 44.36 on FLORES and 47.90 on XQuAD. Pick the new model on FLORES `dev` only and report the devtest score.** Also `src/mt.py` loads one model class (`AutoModelForSeq2SeqLM`) with no per-model input handling: NLLB needs `tokenizer.src_lang="hin_Deva"` and a forced `eng_Latn` start token, and IndicTrans2 needs `trust_remote_code` plus its own preprocessing, so both are code, not config. `release()` already exists to free GPU memory between models.
- [x] **X2.2 Translate-test for every system on T3 `hi-en`.** Encode the translated questions (`kind="query"`; the encoder cache already supports a kind tag, so use a new dataset tag) and retrieve in `pool_en` with the *unmapped* English vectors; static systems skip Procrustes. Log it as a new setting such as `hi-en_tt`. Also log the sum of the direct and translate-test scores. Reference per system is its en–en row. **Done, and this is the largest single result in the phase.** Implemented as `run_eval.py --translate-test` (a flag, not a new setting id, so `parse_setting` stays strict) with `xquad.with_queries`, which swaps the query strings and sets `query_lang` to the document language — which makes every downstream path skip Procrustes by itself rather than needing a parallel code path. T3 `hi-en` Recall@1: `w2v` .234→**0.446**, `ft` .216→**0.458**, `labse` .231→**0.440**, `me5` .597→**0.844**. **Every system closes 78–83% of its own en–en gap**, so the cross-lingual penalty is mostly a *query-side* problem, which reframes X1.3. Translate-test also **collapses the static-vs-pretrained difference**: the three static/LaBSE rows land inside a 0.018 band and only `me5` separates, so the H1 gap analysis must report translate-test separately. `bm25_mt` needs no `_tt` row (it already translates) and combining the two flags raises; T3b rejects the flag. 7 tests in `tests/test_translate_test.py`. *On the checklist's "also log the sum of the direct and translate-test scores": not logged as a sum, because summing cosines from two different encoders is not a meaningful score — that is what X2.4's calibrated fusion does properly.*
- [ ] **X2.3 BM25 tuning.** Grid over `k1` and `b`, a Hindi stopword list, and optionally character 3–5-grams, set in `configs/models.yaml` under `baselines.bm25`. `rankers.bm25_scores` rebuilds the index and re-tokenises candidates on every call, so tokenise once for a grid. A single T3 BM25 run takes about 30 s in your log, so a 16-config grid is fine. Tune on the cross-fit folds. Done when `bm25-tuned` rows exist for T3 `en-en`, `hi-hi` and T3b.
- [ ] **X2.4 Hybrid fusion.** New `src/fusion.py` with reciprocal rank fusion (k from 10 to 100) and a z-scored weighted sum. Inputs must be full score matrices, so recompute them from cached embeddings and BM25. Components: dense direct, dense translate-test, BM25(+MT). Apply to **all four** systems (w2v, ft, LaBSE, mE5), not only mE5. At most three tuned parameters, cross-fit, and compare with the X1.1 oracle. Do not fuse rankings over differently sized pools. **Blocker found: there is no full-score-matrix helper anywhere in `src/`.** `parallel.retrieve_by_cosine` and `rankers.bm25_scores` both return only ranks, and `retrieval.cosine_topk` returns top-k. Fusion needs a `scores()` path that returns the 1,190 x 10,240 matrix (about 48 MB float32, fine) for each component, and `bm25_scores` already returns a full matrix, so the dense side is the missing half. Write it once and cache it, since X2.4 needs it for every system and setting. Note that `rankers.bm25_scores` re-indexes the candidate pool on every call, which is the X2.3 optimisation as well.
- [ ] **X2.5 Paragraph chunking.** Already in `PLAN.md` S30 as optional and third on the Appendix C cut list, so reinstating it needs a D-entry (D45).
  - Split with `textproc.sentence_split`; encode sentences or 2-sentence windows with `kind="passage"`; score by max and by mean of the top two.
  - Run in `hi-hi`, `hi-en` and `en-en`, for LaBSE, mE5 and (for parity) static SIF vectors over sentences. Also try LaBSE at `max_len` 512; the cache sidecar records `max_len`, so no stale reuse.
  - This answers the open question in the report: LaBSE is .445 on `hi-hi` but .231 on `hi-en`, so is the weakness truncation, pooling or representation?

---

## Tier 3: static family

- [ ] **X3.1 Training hyperparameter search.** Allowed as written by D10 and S19: select on MUSE-train CV only, apply the same config to both languages and both models.
  - Order: `epochs` {5, 10, 20} × `min_count` {5, 3}; then `window` {3, 5, 10}, `negative` {5, 10}, `sample` {1e-3, 1e-4, 1e-5}; fastText `min_n`/`max_n` last.
  - Code: `static.training_params` does not read `sample`, so add it. The summary JSON from `static.train` records only `epochs` and `workers`; make it echo every parameter plus a config hash, because you need that for the effort ledger.
  - Each config goes in its own `--static-root`. Reuse the frozen `candidates_*.txt`; **do not re-run `build_candidates.py`**, otherwise the shared pools (98,069 / 112,703) change and every comparison breaks. A lower `min_count` only adds vocabulary, so the frozen pool stays valid.
  - Selection: `run_eval.py --task t1_bli --cvfreq` for both directions, plus a check on the lowest-frequency fifth of the train words, because the CV band is much more frequent than the test band.
  - **Don't reuse the selection data as H2a evidence.** `hi-en_cvfreq` is also the "very-frequent band" that S41 uses for H2a (static matches pretrained on frequent words). If you pick hyperparameters on that band and then report the same band, the tuned static number is optimistic and the frozen one is not. Either select on CV folds 1–4 and report fold 5 untouched (for tuned and frozen alike), or report H2a for tuned systems only on the MUSE-test top tercile, which selection never saw.
  - Hardware: set `workers` to 14–16 for the search (D09 already accepts non-exact runs). Speed reference from your log: 350 s (w2v) and 603 s (fastText) per language at 5 epochs, so scale roughly with epochs. A fastText model holds a 2.4 GB n-gram table; never run two fastText jobs at once on 16 GB.
  - Tune w2v first; carry the shared winners to fastText and verify with a few fastText configs.
- [ ] **X3.2 SIF tuning.** Grid over `a` (default `DEFAULT_A = 1e-3`) and the number of removed components (1–3). `fit_pc` returns only the first component and `remove_projection` takes a single 1-D vector, so extend both to top-k. Tune on FLORES dev rows, report on devtest, and use the cross-fit folds for T3 and T3b (needs D42). Run once on the frozen vectors to see sensitivity, then redo after X3.1.
- [ ] **X3.3 Better mapping.** In `src/embeddings/align.py`, in this order:
  1. Clean the seed dictionary. D25 shows seed top-1 of .326 rising to .665 on one-to-one pairs, so many-to-one pairs are hurting the fit.
  2. Normalise, centre, normalise; iterative refinement; CSLS k in {5, 10, 20} (`alignment.csls_k` in `configs/models.yaml`).
  3. RCSLS last. It matches the alignment method behind `ft_ref`, so it pairs directly with X1.5.
  - Select on T1 CV. Plain Procrustes stays as the frozen row. A linear map applies to SIF vectors directly, so re-score T2 and T3 with the better map.
- [ ] **X3.4 Late interaction for static vectors (T3 `hi-en` and T3b).** score(q, d) = Σ idf(qᵢ) · maxⱼ cos(map(qᵢ), dⱼ), with IDF from the `distractor` shard text. Don't materialise per-document word vectors: compute each query word's similarity to the whole vocabulary once, then take per-document maxima over each document's word ids. This tests the "averaging dilutes the query" explanation in the report.
- [ ] **X3.5 w2v + ft ensemble.** Average the two CSLS similarity matrices (weight chosen on CV). Label it clearly: two models against one pretrained system.
- [ ] **X3.6 Scaling curve.** Train on 10%, 25%, 50% and 100% of `wiki.<lang>.tok.txt`, the same fraction in both languages, and plot T1 P@1 against tokens. This tests "corpus size is the strongest explanation" with your own data, before spending effort on external corpora (X4.3).

---

## Tier 4: separate system classes (report in their own tables, never in the family comparison)

- [ ] **X4.1 Cross-encoder reranker** over the top-k of the best hybrid, with k from X1.1. A multilingual cross-encoder of around 0.5B parameters fits in 6 GB in fp16. Check its model card for training on MIRACL or XQuAD-like data and flag it as in-distribution if so. Report first-stage Recall@k as the ceiling.
- [ ] **X4.2 Contrastive fine-tune of LaBSE.** Full fine-tuning will not fit in 6 GB with AdamW: most of LaBSE's roughly 470M parameters are the 500k-token embedding matrix (confirm with a one-line parameter count). Freeze it, use a small batch and gradient checkpointing. Train on Hindi query–passage pairs that are not XQuAD and not MIRACL-dev (check licences), re-run T2 afterwards to detect forgetting, and note that T3b is only out-of-domain if MIRACL-train was not used.
- [ ] **X4.3 More Hindi data** (CC-100, OSCAR, IndicCorp). Only if X1.5 and X3.6 point to data. It breaks the matched-token design (D12), so run a matched scale-up and a Hindi-only scale-up as two extended rows, and apply your FLORES, XQuAD and MIRACL contamination filters to the new text.
- [ ] **X4.4 Stretch.** Training on Stanza-lemmatised Hindi (a diagnostic for the inflection explanation, since MUSE targets are surface forms); a third pretrained encoder as a robustness row.

---

## Tier 5: finish `PLAN.md` on the final numbers

- [ ] **X5.1 Second freeze.** After Tiers 2–3, add a D-entry and a tag (for example `experiments-frozen-v2`), then regenerate every table from `results/per_item/` with `scripts/make_table.py`. No tuning after this point.
- [ ] **X5.2 S34 gap analysis.** D07 rule on frozen rows only (that is what D30 and the H1 decision rule expect), plus the 2×2 grid for frozen and for tuned rows, and a small separate table for extended rows. No H1 verdict until this is done (D30).
- [ ] **X5.3 S35–S45 on the final static vectors.** Frequency bins, morphology, vocabulary layers, named entities, shuffling and the failure taxonomy all read per-item files, and the taxonomy samples failures for the "best static" and "best pretrained" systems. Decide *before* sampling whether the static system is the frozen or the tuned one, and keep that choice consistent. Never-cut items in Appendix C: S34, S39, S43–S45 and the report.
  - **Label once, score many.** The Stanza lemmas (S36), vocabulary layers (S37) and entity density (S38) depend only on the test words and sentences, not on any system. Compute them once and reuse them for frozen and tuned rows. Parametrise each analysis script by system tag so a re-run on tuned rows is one command.
  - **Fix the query set.** Score tuned static rows on the frozen T1 common query set (1,458 and 1,416 queries). A lower `min_count` enlarges the vocabulary, so D06 would otherwise quietly admit more queries and break paired comparisons.
  - **S39 shuffling.** The "drop must be exactly 0" assertion only holds for monolingual `bm25` and the direct static systems. `bm25_mt` and every translate-test row (X2.2) send the shuffled Hindi through MT, which is order-sensitive, so assert zero only where it is true and report the MT-based rows separately. This bears on H3's wording ("hurts only the pretrained models").
  - **Taxonomy.** LaBSE has no `hi-en` failures on T2 (2,009 of 2,009 correct), so under D07 its sample can only come from T3. Report how many frozen failures are still failures in the tuned system (no labelling needed); that persistence rate tests whether a category is a property of Hindi or an artefact of under-training or truncation.
- [ ] **X5.4 Report edits.**
  - Replace Section 4 (text below).
  - Add the T3 `hi-hi` and `en-hi` columns to Table 4. `docs/RESULTS.md` has them, but the report's Table 4 omits them while the text quotes .801, .804 and .445.
  - Qualify the `ft_ref` comparison (X1.5) and the `cvfreq` sentence.
  - Add: effort ledger (system, track, knobs searched, configs tried, selection data, compute), parity table, delta-versus-frozen per intervention with paired intervals, and the cross-lingual penalty table below.
  - Limitations: contamination notes for any new MT or reranker model, the T3b overlap result, seed variance, Hindi-only versus matched data.
  - Keep the sentence that this is a comparison of systems, not an estimate of the causal effect of pretraining.

Cross-lingual penalty on T3 (Recall@1, en–en minus hi–en; current values from your Table 4). Re-fill it as each tier lands; it is a clean RQ1 quantity:

| System | en–en | hi–en | Penalty |
|---|---|---|---|
| BM25 (hi–en uses MT) | .835 | .399 | .436 |
| w2v | .499 | .234 | .265 |
| ft | .523 | .216 | .307 |
| ft_ref | .564 | .244 | .320 |
| LaBSE | .485 | .231 | .254 |
| mE5 | .913 | .597 | .316 |
| MuRIL | .295 | .098 | .197 |

---

## Decision-log entries to add (next free number is D41)

- **D41**: Second phase opened after the mid-point numbers were seen. Supersedes D40 (freeze). Defines the `frozen` / `tuned` / `extended` tracks and the `--tag` naming convention.
- **D42**: Amends D10. FLORES dev rows may be used to select SIF parameters and the MT model; XQuAD and MIRACL cross-fit folds may be used for BM25, fusion and rerank depth. Reports use FLORES devtest rows or pooled out-of-fold scores.
- **D43**: T3 intervals resample the gold paragraph, not the question; query-level intervals are kept as a sensitivity check.
- **D44**: Static hyperparameter search specification (grid, selection metric, same config for both languages and models) and the decision to keep the frozen candidate pools.
- **D45**: Chunked-paragraph encoding reinstated (it was cut item 3 in Appendix C), if X2.5 is done.
- **D46**: Any external-data scale-up is `extended` and breaks D12 by construction; T3b overlap result and its handling (X1.7).

## Replacement text for Section 4 of the report

> **4 Evaluation protocol.** Every metric is reported with a 95% percentile bootstrap interval, 1,000 resamples, seed 42. The resampling unit is the query, except on T3, where it is the gold paragraph because about five questions share one (D43). Differences between systems use a paired bootstrap on the same units. Four decisions were fixed before any number was produced: one candidate pool per language and task; one Procrustes map per direction; the SIF component fitted only on held-out text; and the rule that picks the best static and best pretrained system. After the mid-point results were seen we opened a second phase (D41). Rows labelled *frozen* follow the four original decisions unchanged. Rows labelled *tuned* keep the system but change settings selected on development data only: MUSE-train cross-validation, FLORES dev, or the held-out folds of a cross-fit on XQuAD and MIRACL (D42, D44); candidate pools and query sets are unchanged. Rows labelled *extended* add components or change the system class (query translation, lexical hybrid, reranking, fine-tuning, additional training data) and are reported in separate tables. The original selection rule is applied to the frozen rows, and we additionally report all four static-by-pretrained pairings. Every post-mid-point change is listed in the decision log with its date and rationale (D41–D46), and the tuning effort per system is recorded in Table X.

---

## Not checked, and left out

**Not checked from here**
- Whether CUDA works on your machine today (X0.1).
- What supervision the released `ft_ref` alignment used (X1.5). I confirmed RCSLS from the fastText page, nothing more.
- Model ids, licences and loading details for NLLB, IndicTrans2 and any reranker come from my memory of their cards. Verify them before relying on them.
- I ran no experiments, so none of these items has a measured gain yet. The reference points quoted are existing rows only.

**Considered and left out:** pseudo-relevance feedback (another tuned parameter, uncertain gain), LLM-based query translation (hard to reproduce, different system class), CBOW and embedding-dimension sweeps (little value for the cost), fine-tuning mE5 (same system-class issue as X4.2 with more compute).
