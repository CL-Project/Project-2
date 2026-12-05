# Decision log

Every pre-registered or post-hoc decision that affects results. Decisions fixed **before** evaluation are marked
*pre-registered*; anything changed later needs an entry here saying why, and a note in the report's limitations.
`AGENTS.md` sections 8 and 9 are the source of truth if this file and the rules ever disagree.

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D01 | pre-registered | **One Procrustes mapping per direction.** `W_hi_en` is fitted on `hi-en.0-5000.txt`, `W_en_hi` on `en-hi.0-5000.txt`; each direction is evaluated on its own `5000-6500` test file. Hindi is mapped into English space (`X W`), English into Hindi space via `Y W^T`. | fixed | PLAN S21, AGENTS.md §10.6. A shared mapping or a shared test file would leak across directions. |
| D02 | pre-registered | **One shared candidate vocabulary per language**, top 200,000 words by our Wikipedia counts, common to every system in a task and setting. | fixed | PLAN S20, AGENTS.md §9.2. Removes pool-size as a confound between static and pretrained systems. |
| D03 | pre-registered | **SIF first principal component is fitted on held-out Wikipedia text**, never on test data: 100,000 `fit`-shard sentences for sentence-level tasks, 20,000 `fit`-shard paragraphs for paragraph-level tasks (T3), per language. | fixed | PLAN S25, AGENTS.md §10.4. Fitting the PC on the evaluation set would be leakage. |
| D04 | pre-registered | **Wikipedia article shard split**: 90% `train`, 5% `distractor`, 5% `fit`, assigned by a deterministic hash of the article title, disjoint by article id. | fixed | PLAN S12, S28. Keeps training text out of the T3 distractor pool and the PC fit. |
| D05 | pre-registered | **T3 distractor design**: 10,000 paragraphs per language from the `distractor` shard only, 40 to 250 whitespace tokens, deduplicated, sampled with seed 42. Any English distractor sharing an 8-token shingle with an XQuAD English paragraph is dropped. Pool = 240 XQuAD paragraphs + distractors. | fixed | PLAN S28, AGENTS.md §10.4. Paragraph-length distribution of gold vs distractor is reported so length cannot act as a silent shortcut. |
| D06 | pre-registered | **T1 common query set**: primary metrics use only queries that are in the shared source candidate list, in the vocabulary of *every* static system, and have at least one gold translation in the shared target candidate list. `n_items` and `n_excluded` are always reported; coverage-aware P@1 over the full test set is secondary. | fixed | PLAN S22. Makes systems comparable without hiding OOV losses. |
| D07 | pre-registered | **Best static / best pretrained selection rule**: highest MRR on **T2 hi-en**, static within `{w2v, ft}`, pretrained within `{labse, me5}`. Controls (`muril`, `ft_ref`, `ft_cc`) are never eligible. | fixed | PLAN pre-registered design table, AGENTS.md §9.3. Fixed before results so it cannot be cherry-picked. |
| D08 | pre-registered | **Global seed 42** for numpy, torch, python `random`, gensim, sampling and bootstrap (1,000 resamples, percentile CIs). | fixed | `configs/tasks.yaml`, AGENTS.md §7. |
| D09 | pre-registered | **gensim `workers=8` is not exactly reproducible**; trained vectors are saved to `data/vectors/static/` and the run-to-run variability is reported instead of claiming bit-exact reproduction. | fixed | AGENTS.md §7, §12. `workers=1` would be exactly reproducible but far too slow on this laptop. |
| D10 | pre-registered | **No tuning on evaluation data.** MUSE test pairs, FLORES, XQuAD, MIRACL and the polysemy probe are evaluation-only; any static hyperparameter change must be cross-validated on the MUSE **train** pairs (S24) and recorded here. | fixed | AGENTS.md §9.1. |

## Skeleton reconciliation (S03)

- The dropped fourth static-vector family (see `PLAN.md` §0, "Dropped on purpose") removed from `configs/models.yaml` and from the `static.py` / `train_static.py` docstrings: the proposal does not include it.
- `sib200` removed from `configs/data.yaml`: not part of the proposal.
- `stanza` and `regex` added to `pyproject.toml`. `nltk` was **not** added: nothing in the plan needs it.
- The probe-set TSV header now matches the S40 schema exactly.
- `docs/` created (S00).
- No `app/` directory and no demo code exist (confirmed).
- README research questions rewritten to the proposal's RQ1 (with H1 to H3) and RQ2.

## Data pipeline (S10 to S13)

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D11 | 2026-11-15 | **Wikipedia dump pinned to `20231101`** (`configs/data.yaml` → `wikipedia.dump_date`). Hindi is downloaded fully; English is streamed and never stored. | fixed | PLAN S10/S12, `AGENTS.md` §4. Pinning the date makes the corpus reproducible; streaming English avoids a >20 GB download on a 16 GB laptop. |
| D12 | 2026-11-15 | **English `train` is capped at the Hindi `train` token count** (37,000,208 vs 37,000,208 in the current build, 0.000% apart). English articles are streamed in a seeded shuffled order (`t3_distractors.seed` = 42, shuffle buffer 10,000) and processing stops when the target is reached. | fixed | PLAN S12 step 5, `AGENTS.md` §4. Equal-sized corpora are required for the static comparison; the seeded shuffle keeps the choice random rather than "first N articles". |
| D13 | 2026-11-15 | **Contamination filter compares tokenized sentence keys**, not raw strings: a `train` sentence is dropped when its `tokenize()` output equals that of a FLORES dev/devtest sentence or an XQuAD context/question/answer sentence of the same language. Keys shorter than 3 tokens are not indexed. | fixed | `AGENTS.md` §10.4, PLAN S13. Raw-string matching fails because `sentence_split` strips the terminal danda/period; indexing short answers ("A", "W") inflates the removed count with strings that `MIN_TOKENS` would drop anyway. |
| D14 | 2026-11-15 | **`data/` contents are git-ignored** (`.gitignore`), with `.gitkeep` files retaining the directory structure; `__pycache__`, `.venv` and LaTeX build output are ignored too. | fixed | `AGENTS.md` §12. The corpora are several GB and must never be committed. |

## Encoders and T2 (S14 to S18)

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D15 | 2026-11-15 | **LaBSE and mE5 are loaded through `sentence-transformers`, MuRIL through `transformers` with fp32 masked mean pooling.** | fixed | Both ST models ship a pooling module, and LaBSE also a dense projection (`2_Dense`); mean-pooling the base transformer by hand would silently produce a different representation than the model card describes. MuRIL has no ST pipeline, so it follows PLAN S14 ("`AutoModel` with mean pooling over the attention mask"). Means are accumulated in fp32 even under fp16 (`AGENTS.md` §10.7). Verified: unit rows, identical strings cosine 1.000000, reorder delta 0 (LaBSE/mE5). |
| D16 | 2026-11-15 | **MuRIL scores far above the level PLAN S16 anticipated and is left unchanged.** T2 hi-en Acc@1 = 0.971, en-hi 0.895 (LaBSE 1.000/1.000, mE5 0.999/1.000). | recorded, not tuned | PLAN S16 says explicitly: "do not 'fix' MuRIL, it is a control". It stays ineligible to be "best pretrained" under D07. The report states that the pre-run expectation was wrong and gives the measured numbers. |
| D17 | 2026-11-15 | **T2 scores with plain cosine, and gold ids are matched by normalized text, not by position.** | fixed | PLAN S15 specifies cosine for T2. Pooled FLORES dev+devtest has no duplicate sentences (2,009/2,009 unique in each language, checked), but matching by normalized text means a future duplicate can never create a spurious rank; the candidate list stays in pair order, so row *i* is pair *i* in both languages. |
| D18 | 2026-11-15 | **`bm25_mt` on T2 is `hi-en` only; other settings raise instead of running.** | fixed | PLAN S17: cross-lingual BM25 is defined only through MT of the Hindi query into English. Refusing the other directions prevents a meaningless row from being logged. |
| D19 | 2026-11-15 | **Embedding cache naming**: `<system>/<dataset>_<lang>.npy` as in `AGENTS.md` §8, plus an optional `_<kind_tag>` suffix when one dataset and language need several caches (for example a T3 query pool and a passage pool). | fixed | One cache per (system, dataset, language, kind, max_len, prefix) is required for correctness; the sidecar records every field and the text digest, and a mismatched sidecar forces re-encoding instead of reusing stale vectors. |
| D20 | 2026-11-15 | **Truncation counts are measured with the tokenizer, before truncation, including special tokens**, and stored in the cache sidecar as `n_truncated`/`truncated_fraction`. | fixed | `AGENTS.md` §10.3 requires the count to be logged and discussed; special tokens count because they consume the budget. T2 has 0 truncated inputs; T3 paragraphs are where this will matter. |

## Static pipeline and T1 (S19 to S25)

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D21 | 2026-11-19 | **Static training hyperparameters made explicit**: `sg=1` (skip-gram, as PLAN S19 requires) and fastText `bucket=2,000,000` (gensim's default, written out so a gensim change cannot silently alter it); types capped at 200,000 per language with `max_final_vocab`. | fixed | PLAN S19/S20, `configs/models.yaml`. Trained vocabularies: 140,590 (hi) and 147,988 (en); the small Hindi corpus is the binding constraint. |
| D22 | 2026-11-19 | **fastText is saved as a full model and also exported to a `KeyedVectors` file holding the correct in-vocabulary vectors (word + n-gram sum).** Evaluation loads the export. | fixed | A fastText word vector is the sum of its word and n-gram vectors, so `wv.vectors_vocab` alone is wrong; `wv[word]` needs the 2.4 GB n-gram table. The export is produced once while the trained model is still in memory. |
| D23 | 2026-11-19 | **Shared T1 candidate pools are 98,069 (hi) and 112,703 (en) words**, not the 200,000 target, because the pool is the intersection with the static vocabularies (`w2v`, `ft`, first 200k lines of aligned `ft_ref`). Chance P@1 is therefore 1/112,703 for `hi-en` and 1/98,069 for `en-hi`. | recorded | PLAN S20/D02 requires one pool for all systems; the intersection is the binding constraint. Coverage counters in `docs/DATA.md`. |
| D24 | 2026-11-19 | **T1 primary retrieval is CSLS (k=10); cosine is logged as a secondary setting `<direction>_cos`.** | fixed | PLAN S22. CSLS is much stronger for the static systems (w2v `hi-en` P@1 0.376 vs 0.158 with cosine), so the primary/secondary split is not cosmetic. |
| D25 | 2026-11-19 | **Procrustes acceptance check.** On the MUSE train pairs, seed top-1 is 0.326 (`hi-en`, 7,894 usable pairs) and 0.341 (`en-hi`, 8,569) against the seed targets; applying `W.T` instead gives 0.000/0.0002. Restricting to one-to-one pairs (no target shared by several source words) raises it to 0.665/0.699. | accepted | PLAN S21 acceptance. The gap between seed and test accuracy is explained by the many-to-one structure of the seed dictionary, not by a mapping error; the transposed-mapping control rules out a direction bug. |
| D26 | 2026-11-19 | **Sentence/paragraph composition uses the in-vocabulary `KeyedVectors` export for fastText and skips OOV tokens**, counting them. The 2.4 GB n-gram table is never loaded during evaluation. | fixed | PLAN S25 says "skipping OOV words (count them)". The subword path would only matter if OOV lookups were allowed, which would also break the shared-candidate restriction of D02. |
| D27 | 2026-11-19 | **S24 folds**: the unique `hi-en` source words of `hi-en.0-5000.txt` that survive the common-set filter are assigned to 5 folds by a seeded permutation of the sorted word list; each fold's mapping is fitted on the pairs of the other four folds and the five held-out per-item sets are pooled. | fixed | PLAN S24. Reusing the S22 candidate pool keeps the cross-validated band comparable to the test band. |
| D28 | 2026-11-20 | **The full-dictionary coverage view is logged under its own setting tag `<direction>_cov`**, not merged into `<direction>`. Queries outside the common set get rank `n_candidates + 1` and are therefore counted wrong. | fixed | PLAN S22 asks for it as a *secondary* metric; keeping it as a separate tag means the primary common-set numbers cannot be accidentally read as coverage numbers, and `results.csv` stays append-only. Backfilled from the logged CSLS per-item files via `run_eval.py --coverage-only`, which re-runs no retrieval. |
| D29 | 2026-11-20 | **The static T2 SIF numbers were accepted only after three controls ruled out a leak**: shuffled gold labels (Acc@1 0.000000), no Procrustes mapping (0.0010), and random vectors (0.0000). The ablation ladder plain average 0.4515 / SIF without PC 0.7616 / SIF with PC 0.8935 is recorded in `docs/RESULTS.md`. | accepted | PLAN §15 asks for a stop-and-check when a result looks well outside the sanity ranges. It does: the plan expects static T2 to be "modest". The result survives every control, so it is reported as a finding, with the mechanism (a shared first principal component, `cos(pc_hi, pc_en) = 0.978`) named rather than hand-waved. |
| D30 | 2026-11-20 | **No H1 verdict is issued at S26.** The observed ordering is already gap(T1) = 0.134 > gap(T2) = 0.075, the reverse of H1's first inequality, but the verdict belongs to S34 with paired bootstrap CIs over the same queries. | deferred to S34 | `AGENTS.md` §9.5 fixes the decision rule; the checkpoint records the numbers without pre-empting the test. The report must not be written as though H1 were supported. |

## T3 paragraph retrieval and T3b MIRACL (S27 to S33)

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D31 | 2026-11-20 | **XQuAD paragraphs are keyed by the question id, never by row position**, and paragraph ids are assigned to the **sorted** English contexts (`xq-000` … `xq-239`). A gold paragraph therefore keeps the same `pid` in `pool_hi` and `pool_en`. | fixed | PLAN S27 asks explicitly for alignment "through the question id (never by position)". Sorting the English contexts makes the numbering deterministic and independent of file order; the test suite shuffles the English file on purpose to prove that. |
| D32 | 2026-11-20 | **T3 pools are 10,240 paragraphs per language** (240 XQuAD + 10,000 distractors); both languages reached the target with no shortfall. From 32,090 Hindi / 34,034 English `distractor`-shard rows, 17,081 / 17,220 survived the 40-to-250-token filter and deduplication. | recorded | PLAN S28/D05. The Hindi shard was *not* short, so no shard enlargement was needed. The English 8-token shingle filter dropped 2 candidates; Hindi has no overlap filter because XQuAD's Hindi contexts are translations, not dump text. |
| D33 | 2026-11-20 | **Gold paragraphs are longer than distractors** (hi: mean 141 vs 92 tokens; en: 124 vs 84). Reported, not corrected. | recorded | PLAN S28 asks for the distribution to be reported because a large mismatch would let length act as a shortcut. The settings were fixed before any T3 number was produced (D05), so this is a known limitation of the pool design, to be stated in the report, not a post-hoc choice. |
| D34 | 2026-11-20 | **`bm25` runs only on `hi-hi` and `en-en`; `bm25_mt` only on `hi-en`.** Other combinations raise instead of logging a meaningless row. | fixed | PLAN S29: BM25 is lexical and monolingual, and cross-lingual BM25 is defined only through MT of the Hindi query. Same guard as D18 on T2. |
| D35 | 2026-11-20 | **T3 uses a separate paragraph-level SIF principal component**, fitted on 20,000 `fit`-shard paragraphs (not the 100,000 sentences used for T2), cached as `<system>__<lang>__paragraph__<mapped\|plain>.npy`. | fixed | PLAN S25/D03 explicitly requires a paragraph-level component for T3. A sentence component removes the wrong direction from a paragraph vector; the two caches are separate so neither can be loaded by mistake. |
| D36 | 2026-11-20 | **T3 static systems map only the query side**: `hi-en` maps Hindi questions into the English space, `en-hi` maps English questions into the Hindi space, and the same-language settings (`hi-hi`, `en-en`) use no mapping at all. `ft_ref` never uses a mapping. | fixed | Same rule as D01/D24 applied to paragraphs: one Procrustes mapping per direction, applied to the side that has to move before cosine comparison. |
| D37 | 2026-11-20 | **LaBSE's low T3 numbers were investigated and accepted as a finding, not a bug.** Gold-only Recall@1 (`en-en`) is 0.730 and falls to 0.485 once 10,000 distractors are present; a shuffled-gold control gives 0.0008 against a 0.0001 chance level; mean cosine to the best gold paragraph is 0.386 versus 0.112 to sampled distractors. | accepted | PLAN §15 requires a stop-and-check when a result is far outside the sanity range. The cause is a narrow similarity band (mean 0.103, sd 0.073, top-1 margin 0.041), i.e. LaBSE's sentence-level anisotropy on 100-to-250-token paragraphs — not row misalignment. It is reported with the evidence and with the truncation confound (7.26% Hindi vs 3.11% English at 256 tokens), not "fixed" by changing the pool. |
| D38 | 2026-11-20 | **The T3b MIRACL-hi pool is every judged-relevant passage of the 350 dev queries (734) plus 20,000 seeded random passages** from the 506,264-passage Hindi corpus: 20,734 candidates searched out of 506,264. | fixed | PLAN S33 asks for exactly this pool ("all judged-relevant passages … plus about 20,000 random passages … sample to fit the laptop and say so"). MRR@10 treats a rank beyond 10 as 0, which differs from the plain MRR used on T3, so the two are never compared directly. |
| D39 | 2026-11-20 | **T3b runs `bm25`, `labse`, `me5`, `muril`, `w2v`, `ft`; `ft_ref` and `bm25_mt` are not run.** | recorded | PLAN S33 lists the first six. `bm25_mt` is undefined on a monolingual Hindi task; `ft_ref` is a control that the plan does not list for this optional step. |
| D40 | 2026-11-20 | **Experiments frozen at S32.** No new systems and no re-runs except bug fixes recorded here. `ft_cc`, the chunked-LaBSE ablation and S42 A7 were not run before the freeze. | superseded by D41 | PLAN S32. The mid-point rows remain the `frozen` reference set the analyses (S34 to S45) read; D41 opens a second phase without modifying them. |

## Second phase: tuning after the mid-point (2026-11-22)

Opened after the mid-point numbers were seen. D40 still records that the original experiment set is frozen; D41 labels those rows the `frozen` track and allows separately tagged `tuned` and `extended` rows. No entry here changes a frozen row.

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D41 | 2026-11-22 | **Second phase opened; supersedes D40.** Every row carries one of three tracks in its system id via `--tag`: `frozen` (mid-point rows, never modified), `tuned` (same system, settings selected on development data only), `extended` (new components or a different system class). `tuned`/`extended` rows write their own per-item files; `extended` rows are never eligible under D07. | active | `improvement_checklist.md` ground rules. `append_result` rejects unknown columns, so the track is a suffix on the system id (e.g. `w2v-t1`, `me5-rrf`) with `track=… config=…` in `notes`. |
| D42 | 2026-11-22 | **Amends D10.** FLORES `dev` rows may select SIF parameters and the MT model; XQuAD/MIRACL cross-fit folds may select BM25, fusion and rerank depth. Reports use FLORES `devtest` rows or pooled out-of-fold scores. MUSE test, FLORES devtest, XQuAD and MIRACL stay evaluation-only. | active | `improvement_checklist.md` X3.2, X2.1, X2.3, X2.4. Selection is on development data only, never on the row being reported. |
| D43 | 2026-11-22 | **T3 intervals resample the gold paragraph, not the question.** Query-level intervals are kept as a sensitivity check. | active | `improvement_checklist.md` X1.2. About five questions share each gold paragraph, so question-level resampling understates uncertainty. |
| D44 | 2026-11-22 | **Static hyperparameter search**: the grid and selection metric of `improvement_checklist.md` X3.1, same config for both languages and both models, selected on MUSE-train cross-validation. Frozen candidate pools are kept; `build_candidates.py` is not re-run. | active | `improvement_checklist.md` X3.1. D10 already allows MUSE-train cross-validation; this fixes the grid. |
| D45 | 2026-11-22 | **Chunked-paragraph encoding reinstated** (cut item 3 in Appendix C) if that experiment is run; the rows are `tuned` or `extended` accordingly. | active, conditional | `improvement_checklist.md` X2.5. |
| D46 | 2026-11-22 | **Any external-data scale-up is `extended` and breaks D12 by construction.** The T3b overlap result and its handling are recorded here when measured. | active, conditional | `improvement_checklist.md` X1.7, X4.3. |

## Decision-log housekeeping (2026-11-28)

`report/DECISIONS.md` was a stale copy holding only D01–D10; it was removed so that `docs/DECISIONS.md` is the single source of truth (`improvement_checklist.md` X0.3). No other file referenced it.

## X3.4: late interaction roughly doubles static T3, in both languages equally, so the cause is averaging and not translation (2026-11-29)

Late interaction (`score(q,d) = sum_i idf(q_i) * max_j cos(map(q_i), d_j)`) lifts the static systems on T3 a great deal (`analysis/x34_late_interaction.py`):

| setting | system | SIF Recall@1 | late Recall@1 | gain |
|---|---|---|---|---|
| `hi-en` | `ft` | .2160 | **.4084** [.379, .436] | +.192 |
| `hi-en` | `w2v` | .2345 | **.3235** [.296, .350] | +.089 |
| `hi-hi` | `ft` | .4261 | **.6454** [.619, .671] | +.219 |

**The gain is not a cross-lingual effect.** The report's hypothesis was that averaging dilutes the query, which would predict the repair to be worth most where the query and document are in different languages. The monolingual control gains *more* (`+.219` against `+.192`), so the dilution is a property of single-vector retrieval in general, not of translation. What survives is a stronger and more useful version of the claim: a static sentence vector throws away word-level evidence in either language, and keeping it recovers a large amount of retrieval accuracy. It also explains why `ft` and `w2v` are close under SIF (.216 / .234) but separate under late interaction (.408 / .324): with per-word matching the quality of the individual word vectors finally matters.

Even so, late interaction does not make the static family competitive with the encoders. `ft` at .408 (`hi-en`) and .645 (`hi-hi`) stays well below `me5` at .597 and .801, so the family gap H1 rests on is intact. `w2v` benefits less than `ft`, which is consistent with X1.5's finding that subword information is a large part of the fastText advantage.

Choice of IDF source matters for reproducibility: the table is estimated on the first 50,000 paragraphs of the same `wiki.<lang>.para.tsv` shard the distractor pool was drawn from, so no question text contributes to it.

## X3.3: cleaning the seed dictionary makes the map worse, and D25's premise is selection bias (2026-11-29)

The checklist asks for the seed dictionary to be cleaned first, on the strength of D25's "seed top-1 of .326 rising to .665 on one-to-one pairs". Run under the T1 cross-validation protocol, cleaning `hi-en` from 7,894 usable pairs down to the 1,773 that are one-to-one makes T1 **worse**: selection P@1 .4919 -> .4149 and held-out .4846 -> .4119 (`analysis/x33_better_mapping.py`).

The reason is that D25 compared two different *pair sets* under two different *fits*, so the improvement it measured was selection bias, not fit quality. Holding the mapping fixed and splitting the evaluation pairs shows it directly: with a single mapping fitted on all 7,894 pairs, top-1 is .4090 on the one-to-one subset and .3063 on the ambiguous subset. One-to-one pairs were always easier to retrieve, because a word with several translation candidates is ambiguous by construction. Fitting on the easy, well-separated subset and then scoring on the same subset therefore flatters it.

The second direction is the decisive one. A map fitted on the 1,792 one-to-one pairs scores .6959 on those same pairs but only **.2579 over all 7,894** and .1293 on the ambiguous ones, against .3296 for the map fitted on everything. So cleaning throws away three quarters of the supervision to optimise the quarter that was already easy. **Dictionary cleaning is rejected and the frozen Procrustes row is unchanged.** This also removes any reason to expect RCSLS (step 3) to help, since it addresses an alignment-quality problem that the numbers say is not the bottleneck.

Recorded because it contradicts a decision in the log rather than merely adding to it, and because a future reader who trusts D25 would spend the same effort and make the map worse.

## X3.2: the frozen SIF setting is already the dev-selected optimum (2026-11-29)

Grid over `a` in {1e-1, 1e-2, **1e-3**, 1e-4, 1e-5} x components removed {0, 1, 2, 3}, selected on FLORES **dev** and reported on **devtest** (D42), on the frozen vectors (`analysis/x32_sif_tuning.py` → `results/analysis/x32_sif_grid_{ft,w2v}.csv`).

| system | selected on dev | frozen default | devtest Acc@1 |
|---|---|---|---|
| `ft` | components 1, `a` = 1e-3 | identical | 0.848 |
| `w2v` | components 1, `a` = 1e-3 | identical | 0.795 |

**The default wins on both systems, so SIF needs no tuning and no tuned row is added.** `fit_pc` and `remove_projection` were extended to top-k components as the item asked (tested, and backwards compatible), but removing a second or third component never helps: at `a=1e-3` the devtest Acc@1 is 0.848 with one component, 0.844 with two and 0.842 with three for `ft`. The surface is sharply peaked in `a` and flat in the component count — 1e-3 gives 0.848 against 0.731 at 1e-2 and 0.786 at 1e-4 — which is a useful report point: the SIF smoothing constant is a real hyperparameter that a coarse grid would miss, while extra anisotropy removal is not.

Note the selected setting is the frozen one *and* the dev/devtest numbers agree to within 0.014, so the choice is not an artefact of the selection split.

## Performance: the CSLS hubness term was a host round-trip bottleneck (2026-11-29)

`hubness_mean` computed every score block on the GPU and then moved it to the host to run the reduction, so a 98,069 x 112,703 term took **170 s** — and X3.1's cross-validation needs one per fold per configuration, which would have put the search out of reach. Keeping the running top-`k` on the device (`_hubness_mean_torch`) takes **6.9 s**, a 25x speedup, because only the block being multiplied is transferred and `topk` runs in place with `copy_`.

The value is unchanged: the result is the mean of the `k` largest cosines per candidate, and the order of the selected sources does not affect a mean. Verified two ways: the GPU and host paths agree to 9e-8 (float32 noise) on a 3,000 x 4,000 toy case, and both are pinned in `tests/test_retrieval.py`. The host path is kept for CPU-only machines and as the reference the GPU path is tested against.

The same figure explains why the frozen rows were produced at 200-210 s per T1 run: that cost was this bottleneck, not the retrieval itself.

## X2.5: LaBSE's long-paragraph collapse is pooling, not truncation (2026-11-28)

The report left an open question: LaBSE is far weaker on `hi-en` (.231) than on `hi-hi` (.445), and X1.3 showed its accuracy collapsing on long gold paragraphs. Is that truncation, pooling, or representation? Chunking answers it (`analysis/x25_chunking.py` → `results/analysis/x25_chunking.csv`, `x25_chunking_by_length.csv`; D45 covers reinstating this).

T3 `hi-en` Recall@1:

| system | whole paragraph | chunk, max | chunk, mean of top two |
|---|---:|---:|---:|
| `labse` (`max_len` 256, 2-sentence chunks) | 0.231 | **0.354** | 0.298 |
| `labse` (`max_len` 512, **1-sentence** chunks) | 0.231 | **0.404** | 0.392 |
| `me5` (2-sentence chunks) | **0.597** | 0.546 | 0.551 |
| `w2v` (1-sentence chunks) | 0.234 | 0.244 | 0.234 |
| `ft` (1-sentence chunks) | 0.216 | 0.249 | 0.236 |

**It is pooling, and truncation is ruled out three ways.** (a) Raising LaBSE's `max_len` from 256 to 512 leaves whole-paragraph Recall@1 *exactly* unchanged at 0.2311, while chunking at the same 512 lifts it to 0.4042 — if truncation were the cause, the larger window alone would have helped. (b) LaBSE truncates only **3.1%** of paragraphs at 256, far too few to explain a collapse from 0.496 to 0.049 across length buckets. (c) The collapse is concentrated in the long buckets and chunking repairs exactly those: at [175,250) LaBSE goes 0.039 → 0.302 and at [250,+) 0.049 → 0.488.

**mE5 is the opposite case and is already fine.** It holds long-paragraph accuracy without chunking (0.512 at [250,+), 0.519 at [175,250)) and chunking slightly *hurts* it (.597 → .546), because an E5 paragraph embedding is trained for exactly this and pooling cleanly over 2 sentences throws away context it was using. So chunking is not a general improvement; it is a repair for an encoder whose sentence-level embedding does not survive being averaged over a long paragraph.

**The static family gains almost nothing** (.234 → .244 for `w2v`, .216 → .249 for `ft`), which is the parity check the checklist asked for and a negative result worth reporting: the static weakness at T3 is not a pooling problem, consistent with X2.2 and X2.4 where static vectors contribute little to any T3 configuration.

Practical consequence for the report: the best LaBSE configuration on T3 `hi-en` is now `labse` + sentence chunking at `max_len` 512 (.404), not .231, and D37's note that LaBSE's low T3 numbers were "accepted as a finding" must be qualified — the finding was that mean pooling over long paragraphs destroys the signal, and chunking recovers most of it. This is an `extended` row by D41 (a new component), so it never enters the family comparison under D07.

## X2.4: z-scored fusion helps, but mostly because BM25 is in the mix (2026-11-28)

Three components per system, all scored against the same 10,240-paragraph pool: the direct dense run, its NLLB translate-test run, and BM25 over NLLB translations (`.7034`). Both fusion methods were **cross-fitted** on two folds (weight and RRF `k` chosen on one half, scored on the other, swapped, pooled), so every query is scored by parameters that never saw it (`analysis/x24_fusion.py` → `results/analysis/x24_fusion.{csv,grid.csv}`, `x24_fusion_summary.csv`).

| system | direct | translate-test | BM25 | best single | **z-score fusion** | gain over best single | X1.1 oracle | fraction of oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `me5` | 0.597 | 0.844 | 0.703 | 0.844 | **0.871** | +0.028 | 0.906 | 96% |
| `labse` | 0.231 | 0.440 | 0.703 | 0.703 | **0.729** | +0.025 | 0.764 | 95% |
| `ft` | 0.216 | 0.458 | 0.703 | 0.703 | **0.715** | +0.012 | 0.756 | 95% |
| `w2v` | 0.235 | 0.446 | 0.703 | 0.703 | **0.720** | +0.017 | 0.755 | 95% |

**Read this carefully, because the headline is smaller than it looks.** Fusion reaches 95-96% of the per-query oracle, which sounds excellent, but the gain over the *best single component* is only +0.012 to +0.028, and for `labse`, `ft` and `w2v` the best single component is BM25. Their own dense representations — direct or translate-test — lose to BM25 alone, so the fusion is mostly "BM25 plus a little dense signal", not evidence that static vectors contribute usefully to a hybrid. Only `me5` has a dense component (translate-test, 0.844) that beats BM25, and only for `me5` is the fusion clearly better than both.

This also means **fusion does not narrow the family gap**: `me5` fused is 0.871 against 0.715-0.729 for the others, a 0.14-0.16 gap, versus 0.13-0.16 before. The X2.2 finding that translate-test collapses the static-versus-pretrained difference does *not* survive adding BM25 as a component, because BM25 contributes equally to all four and therefore cancels out of the difference.

RRF is decisively worse than z-scored fusion everywhere (0.544-0.841 against 0.715-0.871) and always chose its smallest `k` (10-20), i.e. it wants a sharp top-rank emphasis. The z-score weights are informative: `me5` chose 0.2-0.3 on BM25 while the static systems chose 0.7-0.8, which is exactly the "dense is weaker here" pattern above.

Implementation notes: `src/fusion.py` (RRF and per-query z-scored weighted sum, 19 tests) and `retrieval.score_matrix` (the full-matrix path that was missing; before this every retrieval helper returned ranks or top-k). Z-scoring is **per query**, not global, otherwise a component with a wider score range would dominate through scale alone. Components must share one candidate pool and a shape mismatch raises, because fusing runs over differently sized pools is meaningless. The checklist's "at most three tuned parameters" is respected: RRF tunes one (`k`), z-score tunes the dense-versus-BM25 weight with the direct and translate-test weights tied, which is seven configurations.

## X2.3: BM25 tuning buys a length artefact, not relevance (2026-11-28)

Cross-fitted as the checklist requires (2 folds by seeded permutation; choose `k1`/`b`/stopwords on one fold, score the other, swap, pool), over `k1` in {0.9, 1.2, 1.5, 2.0} × `b` in {0.25, 0.35, 0.5, 0.65, 0.75, 0.9} × {no stopwords, 24 Hindi function words} = 48 configurations (`analysis/x23_bm25_tuning.py` → `results/analysis/x23_bm25_grid.csv`, `x23_bm25_tuning.csv`).

The grid chose the **lowest `b`** in every fold: 0.35 for `en-en`, 0.25 for `hi-hi` and T3b. Pooled Recall@1 rises from 0.835 to 0.853 (`en-en`) and from 0.804 to 0.840 (`hi-hi`). Taken at face value that is a gain above the 0.018 effect-size floor. **It is not a relevance gain.** Lowering `b` weakens length normalisation, and D33 says gold paragraphs are longer than distractors (Hindi mean 141 vs 92 tokens), so a low `b` simply rewards long paragraphs:

| `b` | overall R@1 | gold [25,75) | [75,125) | [125,175) | [175,250) | [250,+) |
|---|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.8395 | 0.681 | 0.831 | 0.869 | 0.915 | 0.927 |
| 0.25 | 0.8504 | 0.735 | 0.852 | 0.866 | 0.891 | 0.902 |
| **0.35** | **0.8563** | 0.761 | 0.862 | 0.866 | 0.884 | 0.878 |
| 0.75 (frozen) | 0.8387 | **0.832** | **0.857** | **0.844** | 0.814 | 0.634 |

On the *shortest* gold paragraphs, which cannot benefit from a length bonus, the frozen `b=0.75` is clearly better than the tuned `b`: 0.832 vs 0.761. The entire tuned advantage is the longest bucket (0.634 → 0.927), i.e. it is trading real short-paragraph accuracy for a length shortcut that only exists because of D33. Reporting the 0.853 as a gain would be exactly the failure mode the checklist's "effect-size floor" and D33 caveat are there to prevent.

**Decision: the tuned BM25 configuration is rejected.** `baselines.bm25` keeps `k1=1.5, b=0.75` and no stopword list, so no `bm25-tuned` rows are logged to `results.csv`; the grid and this table are the evidence. The finding is reported instead, because it is a clean demonstration that a cross-fit gain can still be an artefact of the pool design, and it strengthens the X1.3 conclusion that T3's length mismatch must be stated as a limitation.

Side effects that do stand: `src/rankers.py` gained `BM25Corpus`, which precomputes the document statistics and evaluates the same ATIRE formula in numpy. That is 23x faster (1.2 s against 27.3 s for the 1,190 × 10,240 matrix) and bit-identical to `rank_bm25` (max absolute difference 0.0; pinned in `tests/test_rankers.py`), and it reproduces the frozen `bm25 en-en` Recall@1 of 0.835294 exactly. The stopword-list option is wired through the config but is **not** enabled.

## X2.2: translate-test closes 78-83% of the T3 cross-lingual gap (2026-11-28)

Implemented as `run_eval.py --translate-test`, which machine-translates the Hindi queries into English (NLLB-600M, the X2.1 winner), swaps them into the same pool via `xquad.with_queries`, and sets the pool's `query_lang` to the document language. That last step is the whole trick: every downstream path already branches on "same language", so translate-test automatically skips Procrustes for the static systems rather than needing a parallel code path. Results are logged under `<setting>_tt` with `mode=translate_test`, the model name and the cache file in the notes.

T3 `hi-en` Recall@1 (`results/per_item/t3_xquad__<system>-tt__hi-en_tt.csv`):

| system | hi-en direct | **hi-en translate-test** | en-en ceiling | gain | fraction of gap closed |
|---|---:|---:|---:|---:|---:|
| `w2v` | 0.234 | **0.446** | 0.499 | +0.212 | 80% |
| `ft` | 0.216 | **0.458** | 0.523 | +0.242 | 79% |
| `labse` | 0.231 | **0.440** | 0.485 | +0.209 | 83% |
| `me5` | 0.597 | **0.844** | 0.913 | +0.247 | 78% |

Two findings, both material for the report:

1. **The cross-lingual penalty is mostly a query-side problem, not a representation problem.** Every system recovers about 80% of its own en-en ceiling simply by moving the query through MT. That reframes the X1.3 result: the penalty survived every length bucket because it was never about paragraph length, it was about the query side.
2. **Translate-test collapses the static-versus-pretrained difference at T3.** Directly, `me5` is 0.36 above the static systems; with translate-test the three static/LaBSE rows land in a 0.018 band (0.440-0.458) and only `me5` separates (0.844). This is exactly the "parity" clause in the checklist's Ground rules working as intended — the MT step gives every family the same inference-time help — and it means the H1 gap analysis must report translate-test separately from the direct comparison, not pool them.

Parity note for the report: `bm25_mt` is *already* a translate-test system (it translates and then matches lexically), so it gets no `_tt` row; combining the two flags raises. `muril` and `ft_ref` are left out of this pass as controls, and X2.2's checklist item names only w2v, ft, LaBSE and mE5.

## X2.1: NLLB-200 replaces opus-mt as the translation model (2026-11-28)

`bm25_mt` on T3 was limited by its translator, not by BM25: X1.4 measured opus-mt at chrF++ 44.36 on FLORES and 47.90 on XQuAD. Adding NLLB-200-distilled-600M (`analysis/x21_mt_model_choice.py` → `results/analysis/x21_mt_model_choice.csv`):

| model | FLORES dev | FLORES devtest | XQuAD | chrF++ gain over opus (dev) |
|---|---:|---:|---:|---:|
| opus-mt (frozen baseline) | 44.93 | 43.82 | 47.90 | — |
| **NLLB-200-distilled-600M** | **63.18** | **62.44** | **66.31** | **+18.25** |

Selected on **FLORES dev only**, per D42. The gain holds on devtest (+18.62) and independently on XQuAD (+18.41), and only **2.5%** of NLLB's XQuAD translations are identical to opus's, so this is a different model rather than a near-copy. FLORES is NLLB's own benchmark, so the size of the gain there is optimistic; XQuAD is the cleaner check and it agrees.

Effect on T3 `hi-en` (`results/per_item/t3_xquad__bm25_mt-nllb__hi-en.csv`):

| system | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| `bm25_mt` (opus, frozen) | 0.399 | 0.550 | 0.471 |
| `bm25_mt-nllb` (tuned) | **0.703** | **0.834** | **0.763** |

**+.304 Recall@1**, far above the 0.018 effect-size floor, and it now beats `me5` (0.597) with a purely lexical retriever. The gap to the BM25 en-en ceiling of .835 is 0.132 at Recall@1. This is a `tuned` row and never modifies the frozen one.

Implementation notes, all tested (`tests/test_mt_models.py`):

- `src/mt.py` now resolves three families (opus, nllb, indictrans) with defaults filled so that two models can never share a settings dict; the module-level translator is reused only when the settings match, and the model name is part of them.
- NLLB needs `src_lang` on the tokenizer and a forced `eng_Latn` decoder start. A missing target token **raises** instead of generating, because otherwise NLLB silently translates into the wrong language.
- Every model gets its own cache file (`variant_cache_path`), and using the baseline's file with a named model **raises**. The cache records no model id, so the alternative was silently serving opus translations under NLLB's name.
- `run_eval.py` gained `--mt-model`; the run's notes record `mt_model=` and `translation_cache=`.

**Licences (checked on the model cards, not assumed).** NLLB-200 distilled is **cc-by-nc-4.0** — non-commercial, which is fine for a course project but must be stated in the report's limitations; it is not gated. IndicTrans2 is **mit** but **gated**, so access must be requested by a human before a download can succeed (AGENTS.md §14); it is configured but not run. The 1.3B NLLB and IndicTrans2 rows are left for X2.1's "if it helps" step and are not needed for the result above.

## X1.6: seed variance and the effect-size floor (2026-11-28)

D09 promised the run-to-run spread rather than a bit-exactness claim. Measured by retraining at seeds 43-45 into separate `--static-root`s (`analysis/x16_train_seeds.sh`, 12 models, each root trimmed of its n-gram tables because evaluation never loads them under D26) and re-scoring T1 `hi-en` and T3 `hi-en` (`analysis/x16_seed_variance.py` → `results/analysis/x16_seed_variance.{csv,json,raw.csv}`):

| system | task | metric | seed 42 (frozen) | seeds 43-45 mean | sd | min-max | **spread** |
|---|---|---|---|---|---|---|---|
| w2v | t1_bli | P@1 | 0.3759 | 0.3628 | 0.0024 | 0.3615-0.3656 | **0.0041** |
| w2v | t1_bli | P@5 | 0.5473 | 0.5466 | 0.0065 | 0.5425-0.5542 | 0.0117 |
| ft | t1_bli | P@1 | 0.3361 | 0.3333 | 0.0036 | 0.3292-0.3354 | 0.0062 |
| ft | t1_bli | P@5 | 0.4993 | 0.5030 | 0.0091 | 0.4931-0.5110 | 0.0178 |
| w2v | t3_xquad | Recall@1 | 0.2345 | 0.2199 | 0.0068 | 0.2151-0.2277 | 0.0126 |
| w2v | t3_xquad | MRR | 0.3106 | 0.3045 | 0.0043 | 0.3020-0.3094 | 0.0074 |
| ft | t3_xquad | Recall@1 | 0.2160 | 0.2199 | 0.0032 | 0.2176-0.2235 | 0.0059 |
| ft | t3_xquad | MRR | 0.3010 | 0.3026 | 0.0006 | 0.3021-0.3033 | 0.0011 |

**Effect-size floor: 0.018** (largest observed spread, `ft` T1 P@5). The corresponding sd is 0.002-0.009, so a tuning gain must exceed roughly 0.02 at T1 and 0.01 at T3 before it is called real. This number governs every tuned-versus-frozen claim in Tiers 2-3.

Two things this also settles, both by measurement rather than assertion:

- **The frozen static rows are a draw from this distribution, not a fixed reference.** The frozen-minus-seed-mean is +0.013 for `w2v` T1 P@1 and +0.003 for `ft`, i.e. inside or just outside the spread, and negative at T3. So the 0.3759/0.3361 values in the frozen table carry about -0.01 of luck, and the earlier note that "frozen T1 does not reproduce" (+0.0069 for w2v) is ordinary retraining noise of the size measured here, not an error.
- **`ft` is the more seed-stable system at T3** (spread 0.006 against `w2v` 0.013) and the less stable one at T1 P@5 (0.018 against 0.012), which is worth one sentence in the report's limitations.

## D46 (filled): the T3b MIRACL pool is heavily contaminated (2026-11-28)

`src/tasks/miracl.py` samples the pool from the whole MIRACL-hi corpus with no filter against the Wikipedia `train` shard the static systems were trained on. Measured with the same 8-token shingle rule as the S28 distractor filter (`analysis/x17_t3b_overlap.py` → `results/analysis/x17_t3b_overlap.json`):

| subset | overlap with `wiki.hi.sent.txt` |
|---|---|
| all 20,734 pool passages | **81.0%** (16,798) |
| the 734 judged-relevant passages | **90.6%** (665) |
| **control**: 2,000 held-out `distractor`-shard paragraphs | 24.0% (479) |

The control is what makes this interpretable: 8-token shingles fire on ordinary shared Hindi phrasing, so raw overlap alone proves nothing. Held-out Wikipedia text scores 24%; the MIRACL pool scores 81% and its relevant passages 91%. The contamination is real and the relevant rate is the one that matters, because it bounds how much of a T3b score could come from memorised text.

Handling (per checklist X1.7): T3b `w2v` and `ft` rows get a contamination footnote, and the report's Limitations must state (a) this number for the static systems and (b) that LaBSE, mE5 and MuRIL also saw Wikipedia-derived data, so no T3b system is clean. Nothing is retrained with those articles removed: removal is by article title, the shards are hash-assigned, and every system would lose its training data in a different way, which would break D12's matched-token design for a diagnostic task that is optional in the first place (PLAN Appendix C cut item 1). T3 itself is not affected: its pool comes from the `distractor` shard, which is disjoint from `train` by article id (D04).

## X1.5: the `ft_ref` advantage is not a corpus-size effect (2026-11-28)

The report's Section 6 attributes the `ft_ref` − `ft` gap to corpus size. That was never established: the two differ in data, training setup **and** alignment method (released vectors are RCSLS-aligned, ours Procrustes). The unaligned released wiki vectors have the same data and training as `ft_ref`, so fitting our own Procrustes on them decomposes the gap. All four numbers are on the frozen T1 `hi-en` common set (1,458 queries, 112,703 candidates, CSLS k=10), `analysis/x15_decompose_ft_ref.py` → `results/analysis/x15_ft_ref_decomposition.csv`.

| system | P@1 | 95% CI |
|---|---|---|
| `ft` (ours, Procrustes) | 0.3299 | [0.3066, 0.3553] |
| `wiki` + our Procrustes | 0.4540 | [0.4280, 0.4801] |
| `ft_ref` (released, RCSLS) | 0.4829 | [0.4588, 0.5076] |

`ft_ref` reproduces its frozen row exactly (0.48285 both times), which is expected because it loads a fixed pretrained file and never touches our trained vectors. `ft` does **not**: the frozen row (2026-11-19) is 0.3361 and the current vectors give 0.3299, the same non-reproducibility recorded above (D09, the 2026-11-20 rebuild). X1.6 now measures that noise directly: the seed-to-seed sd of `ft` T1 P@1 is 0.0036 over seeds 43-45, and the frozen value sits 0.0027 above their mean, so the 0.006 difference is ordinary retraining noise rather than a discrepancy. Both figures here are on the same frozen query set and pools.

Paired bootstrap (same queries):

- **data and training: +0.1241** [0.0967, 0.1509], i.e. ~81% of the total +0.1529 gap;
- **alignment method: −0.0288** [−0.0494, −0.0075], i.e. our Procrustes *loses* 0.029 against the released RCSLS alignment;
- total: +0.1529 [0.1262, 0.1790].

So the gap is dominated by data/training, not by the alignment method, and the alignment method contributes a small but real amount in `ft_ref`'s favour. "Corpus size is the strongest explanation" is therefore *not* yet supported: data and training setup are confounded with each other exactly as before, and the unaligned-vs-aligned comparison adds a measured alignment penalty of 0.029 rather than assuming one. X3.6 (scaling curve) is the experiment that would separate size from the rest; until it runs, the report must say "data and training setup", not "corpus size".

**`ft_ref` was not aligned on the MUSE test pairs (checked).** Before the mapping, raw cosine top-1 on the MUSE **train** dictionary is 0.373 while on the held-out **test** dictionary it is 0.545 — the test pairs score *higher*, the opposite of what leakage would look like (`results/analysis/x15_seed_leakage.json`). The same diagnostic returns 0.000/0.001 for the unaligned vectors and `ft`, as it must for unaligned spaces. So the `hi-en_cvfreq` cell (0.726) is held out with respect to MUSE, and the checklist's worry that the released alignment might have been fitted on it is not supported. What the released alignment *was* fitted on is still not verifiable from this machine (no README is shipped with the vectors), so the report cites the fastText page for RCSLS and says the supervision is unconfirmed.

## Second-phase plumbing and frozen-row provenance (2026-11-28)

`run_eval.py` gained `--static-root`, `--tag` and `--track`; `train_static.py` gained `--static-root` (X0.4). Acceptance: `--task t1_bli --system w2v --settings hi-en --static-root ~/scratch-x04/static --tag x04b` writes `t1_bli__w2v-x04b__hi-en*.csv`, records `tag=x04b track=tuned static_root=…` in `notes`, leaves `results/results.csv` byte-identical (sha256 checked before/after) and never writes `data/vectors/static/`.

**Two bugs this acceptance run caught, both now fixed and tested** (`tests/test_run_eval_cli.py`):

- The CSLS `r_S` and SIF principal-component caches were keyed by system and pool size only. A retrained model would have silently reused the **frozen** model's cached terms. They are now namespaced by a digest of the resolved static root (`<basename>-<sha256[:8]>__…`), and the frozen root keeps the original names so frozen rows stay reproducible.
- The first version of that prefix used the directory basename, so a temporary root called `static` reproduced the same name as the frozen one. The prefix is now `<basename>-<digest>`, which is unique even when basenames collide.

**The frozen T1 rows do not reproduce from the current vectors, and that is expected.** The logged T1/T2 rows date from 2026-11-19 (`ece3d2f`, e.g. `w2v t1_bli hi-en P@1 = 0.3759`). The vectors were rebuilt on 2026-11-20 (see "Rebuilt artefacts") and D09 states that gensim with `workers=8` is not bit-exact. Re-running T1 `w2v hi-en` on the current vectors gives P@1 = 0.3690, and 66% of per-query ranks differ. I verified this is *not* the newly working GPU: recomputing `r_S` with `backend="numpy"` and `backend="torch"` on the same vectors gives identical P@1/P@5 (0.3690/0.5432), so the GPU path is numerically equivalent at these cosine gaps. The cause is the re-trained vectors (§D09), and it applies to every frozen static row. Consequence for the second phase: **the frozen static rows and any tuned static row are not on the same vectors**, so a tuned-versus-frozen static delta must be computed on the tuned re-run of the frozen configuration, not by comparing to the 2026-11-19 rows. The pretrained rows (LaBSE, mE5, MuRIL, BM25) are unaffected because their embeddings are cached per model id and were computed once.

## Rebuilt artefacts (2026-11-20)

The git-ignored `data/vectors/static/` directory and `data/processed/candidates_*.txt` were absent at the start of Phase 5, so S19/S20 were re-run before S31:

- Trained vocabularies reproduced exactly: 140,590 (hi) and 147,988 (en) for both `w2v` and `ft`; runtimes 350.0 s / 603.1 s (hi) and 358.6 s / 603.1 s (en).
- Shared candidate pools reproduced exactly: 98,069 (hi) and 112,703 (en).
- T1 and T2 numbers were **not** re-run and remain the logged values; only T3 and T3b were produced against the rebuilt vectors. All four static summaries record `seed: 42` and `workers: 8` (D09: not bit-exact run to run).

## D47 (filled): the X3.1 hyperparameter search finds a flat, noise-dominated surface (2026-12-01)

The search was stopped after 11 scored configurations because the surface had already closed, and `base`/`window`/`negative` had all been covered: the full range across every configuration is **0.0223 selection / 0.0246 held-out P@1**, and the selection-to-held-out correlation is only **+0.63**, so neither column separates the configurations by more than the **0.018 noise floor measured in X1.6**.

- **More epochs is worse, monotonically.** Mean over `min_count`, the base stage gives held-out P@1 of **.5328 (5 epochs) > .5297 (10) > .5251 (20)**, and selection mirrors it (.5227 > .5209 > .5128). Training longer encodes more corpus-specific topical co-occurrence and less of the translation-equivalence signal Procrustes needs, so the frozen 5-epoch setting is already at the good end.
- **The selection winner is a noise-level tie-break and does not survive on held-out.** The winner `epochs10_min_count3_window5` scores .5250 selection but **.5297 held-out, which is .0031 *below* the frozen-equivalent `epochs5_min_count5` config (.5328)**. Per the X3.1 rule ("don't reuse selection data as H2a evidence"), the tuned number is not permitted to be reported on the same band, and here it would also be worse.
- `window` matters more than `negative`: `window3` is a clear loser (.5027, the lowest row in the table), `window5`/`window10` are indistinguishable (.5250 / .5237). `negative10` (.5091) trails `negative5` (.5206) but inside noise.

**Consequence for reporting.** X3.1 contributes **no tuned static system**. The frozen config stays the reported one, and the report's X3.1 claim is negative and precise: *on T1 CV, Word2Vec's hyperparameters move P@1 by at most 0.025, which is inside the seed-to-seed noise, and the one consistent trend (fewer epochs is better) is already satisfied by the frozen setting.* This is consistent with X3.2, where the frozen SIF setting was also the dev-selected optimum. No `bm25`-style tuned rows are appended to `results.csv`, exactly as in X2.3.

**Coverage caveat, for honesty.** The `sample` stage (3 configs) and the `ngram` stage did not run: `--set sample=...` was rejected because the key was absent from the frozen config, which crashed the run. The validator now accepts `sample` (`scripts/train_static.py`), verified to reach gensim's kwargs for both models without changing the frozen config. fastText was therefore never searched, and its frozen config is carried forward unverified by this step rather than tuned — say so in the report. Re-running the remaining stages is possible but the surface above gives no reason to expect a different conclusion.

## D48 (filled): late interaction for static vectors helps T3 and hurts T3b, and the difference is a max-pooling length bias (2026-12-01)

X3.4 scores documents with ColBERT-style late interaction, `Σ_i idf(q_i) · max_j cos(q_i, d_j)`, over static vectors. It is the checklist's test of the report's "averaging dilutes the query" explanation.

**On T3 (XQuAD) it is a large win, in both directions and both models** (Recall@1, `ft` / `w2v`):

| setting | `ft` SIF → late | `w2v` SIF → late |
|---|---|---|
| `hi-en` | .2160 → **.4084** (+.1924) | .2345 → **.3235** (+.0891) |
| `hi-hi` | .4261 → **.6454** (+.2193) | .4210 → **.6092** (+.1882) |

**On T3b (MIRACL) the same scoring is clearly worse** — `ft` Recall@10 .7543 → **.6057** and MRR@10 .5266 → **.3927**; `w2v` .7314 → **.5800** and .5073 → **.3707**. So a single averaged paragraph vector is better than per-word maxima there, and the "averaging dilutes the query" story does **not** generalise.

**Why.** The score is a sum of per-query-word maxima with no document-length normalisation, so a long document accumulates larger maxima purely by having more chances to be close to some query word. Measured on T3b (`ft`):

- score↔length correlation **+0.471** per query (mean over queries);
- **70%** of top-1 picks fall in the longest length decile; top-1 documents average **486** tokens against gold's **111**;
- dropping documents longer than 400 tokens (a diagnostic, not a method) lifts R@1 from **.2886 to .3314**, confirming the mechanism.

T3 hides this because its paragraph pool is homogeneous (median 433 chars, mean 497). T3b's pool spans 49 to 2,491 tokens, so the bias dominates.

**Rejected fix, recorded so it is not retried blindly.** Dividing the score by `len(d)^α` collapses retrieval (α=0.5 gives R@1 **.0000**, α=1 likewise), because the useful signal *is* the presence of query words and dividing by length destroys it. Switching `max_j` to `mean_j` also collapses it (.0029), so max-pooling is essential to the method — the bias is intrinsic, not a weighting accident. IDF weights change almost nothing (uniform weights give .2886, identical to IDF).

**Consequence for reporting.** Late interaction is reported for **T3 only**, as a static-family diagnostic with a stated caveat, and must not be presented as a general improvement or folded into the family comparison (D40 already keeps separate classes out of it). The report sentence is that per-word maxima recover much of the cross-lingual penalty on homogeneous paragraph pools but are length-biased and lose to plain averaging on a pool with a long tail, which is a limitation of the method rather than of static embeddings.

## D49 (filled): the w2v + ft ensemble is a real gain, and it is two models against one (2026-12-01)

X3.5 averages the two static CSLS similarity matrices, `w · s_w2v + (1-w) · s_ft`, and selects `w` on CV folds 1-4 with fold 5 held out, as X3.1 and X3.3 do.

| weight on `w2v` | held-out fold 5 P@1 |
|---|---|
| 1.0 (`w2v` alone) | .5400 |
| 0.5 (selected) | **.5748** [.5461, .6055] |
| 0.0 (`ft` alone) | .4887 |

The selected weight is `w2v=0.5`, taken by selection MRR (.6576 at 0.5 vs .6118 and .5696 for the two models alone). The curve is smooth and interior, peaking at 0.5 with 0.4 and 0.6 close behind (held-out .5707 / .5717), so it is not a grid-edge artefact — unlike the X2.3 BM25 sweep, where the optimum walked to the boundary.

**Interpretation and its limit.** Ensembling beats the better single model by **+.0348** P@1 on the held-out fold, which is well outside X1.6's 0.018 noise floor. This is a legitimate static-family result, and it is also **two models against one pretrained system**, which must be labelled that way in the report: it is a model *class*, not extra data, and it does not license the claim that static embeddings close the gap to LaBSE or mE5 on their own. The honest sentence is that static alignment benefits from ensembling across training objectives — `w2v` and `ft` fail on different words — which is a property the pretrained systems do not get to use in this comparison.

**Logged value.** `results.csv` records the **held-out** P@1 (.5748) with its CI, not the selection score (.5856), because the weight was chosen on the selection folds.

## Analyses (S34 to S45)

| # | Date | Decision | Status | Why / where |
|---|---|---|---|---|
| D50 | 2026-12-04 | **H1 verdict is "not supported".** Using the D07 selection (best static `w2v`, best pretrained `labse`) the top-1 gaps are .134 [.102, .165] (T1), .107 [.094, .120] (T2) and -.003 [-.036, .026] (T3). The predicted ordering gap(T1) < gap(T2) < gap(T3) does not hold, so the rule in `AGENTS.md` §9.5 returns "not supported". | recorded (S41) | `analysis/s34_gaps.py` → `results/analysis/gaps.csv`, `gaps_grid.csv`. The gap is also reported as the full 2x2 static x pretrained grid, because the T3 gap is -.003 against LaBSE but +.362 against mE5; a single best-system number hides how sensitive the paragraph result is to the pretrained choice. Translate-test rows are reported separately (`gaps_translate_test.csv`) and never pooled into the verdict (D41). |
| D51 | 2026-12-04 | **The adjacent-difference interval is an unpaired combination of two paired gaps.** gap(T2)-gap(T1) and gap(T3)-gap(T2) compare different query sets (words, sentences, questions), so they cannot be paired at the item level. The interval combines the two tasks' bootstrap gap draws as independent resamples and labels the method in the output. | fixed | `analysis/s34_gaps.py::adjacent_difference`. Conservative; it never manufactures significance the paired gaps do not have. |
| D52 | 2026-12-04 | **H2b is "not supported".** On the Stanza-defined inflected subset (n=225) fastText is +.040 P@1 over Word2Vec with a paired interval [-.018, .093] containing zero. The aggregate ft<w2v ordering is unchanged. | recorded (S41) | `analysis/a1_morphology.py` → `a1_ft_vs_w2v_inflected.csv`. Inflected = surface != Stanza lemma; bucket counts and the Stanza spot-check caveat are in the output. |
| D53 | 2026-12-04 | **Stanza lemma labels are indicative, not gold.** A 30-word spot-check file is exported for verification and the observed error rate is reported as a caveat; the inflected/subset definition rests on these labels. | caveat | `a1_spot_check.json`. `AGENTS.md` §10.11: Stanza is trained on UD news text and is imperfect on isolated Wikipedia words. |
| D54 | 2026-12-04 | **Source-side OOV is zero by construction (D02/D23); target-side coverage is the informative number.** ~97.3% of MUSE test gold translations are in the shared English pool, so about 2.7% are dropped by the shared-candidate restriction. | recorded | `analysis/a2_frequency.py` → `a2_oov_rates.csv`. Reporting source OOV as 0 without explanation would be misleading; the target side is where the restriction costs coverage. |
| D55 | 2026-12-04 | **Vocabulary layers use a priority rule (Perso-Arabic > English > Sanskritic > other loan > unknown) and a large unknown class (~63%) is reported, not filled in.** | fixed | `analysis/a4_vocab_layers.py`, `docs/vocab_layer_rules.md`. PLAN S37: "many words will be unknown; do not guess." |
| D56 | 2026-12-04 | **Shuffle analysis uses three conditions; bag-of-words drop is asserted exactly 0; MT-based rows reported separately.** Effect = shuffled minus re-joined, averaged over seeds. | fixed | `analysis/a6_shuffling.py`. Checklist X5.3: the "drop is exactly 0" assertion holds only for the direct bag-of-words systems, not for `bm25_mt`/translate-test, which translate the shuffled query. |
| D57 | 2026-12-04 | **The polysemy probe is validated and scored only on `verified` rows; drafts are scored only under `--include-draft` and labelled a pipeline demonstration.** The script never marks a row verified. | fixed | `analysis/a3_polysemy.py`. |
| D58 | 2026-12-04 | **S40 probe: 40 rows drafted, marked `draft`.** 8 rows each for कल, आम, सोना and 4 each for बाल, कर, senses balanced; every row passes the A3 structural validator. The rows were later verified and scored (D61). | superseded by D61 | `analysis/probe_set_polysemy.tsv`. |
| D59 | 2026-12-04 | **S44 taxonomy: the labelling apparatus is prepared.** The codebook, the long-format overlap sheets (20 items × 2 annotators) and the 79-item worklist are generated; `validate_labels.py` rejects a non-codebook category. | superseded by D60 | `analysis/taxonomy/CODEBOOK.md`, `analysis/s44_taxonomy_prep.py`. |
| D60 | 2026-12-04 | **S40 and S44 completed with labels.** All 40 probe rows carry labels and all 219 taxonomy rows (100 sampled failures + 79 worklist + 40 overlap-pass rows) carry a primary category; the overlap set has two independent passes so a Cohen's kappa can be computed. The kappa (0.444, n=20) is a reproducibility check on the codebook. Every label is tagged `annotator = A` / `B` so the two passes are distinguishable. Retrieval text for the static systems' failure rows was reconstructed from the cached embeddings and verified to reproduce the logged gold rank exactly before labelling. | recorded | `analysis/s44_apply_labels.py`, `analysis/taxonomy/validate_labels.py`, `results/analysis/taxonomy_*.csv`. |
| D61 | 2026-12-04 | **S40 polysemy probe scored: the 40 rows are marked `verified` with `annotator = A`.** The A3 script scores all 40 verified rows for six systems (`results/analysis/polysemy.csv`, 240 rows; `polysemy_summary.csv`; `polysemy_table.tex`). The result is reported qualitatively with no CIs or significance claims, as the plan requires for n≈40. | recorded | `analysis/probe_set_polysemy.tsv`, `analysis/a3_polysemy.py`. Pass rates: LaBSE and MuRIL 1.00, mE5 .975, ft_ref .950, ft .925, w2v .850 — but MuRIL's margins are near-constant (.003), so its pass rate reflects the bias, not discrimination. |
| D62 | 2026-12-04 | **H2a top-tercile band corrected to the 490-word high-frequency bin (was accidentally the full 1,458-word common set).** `s41_hypotheses.h2a_row` now recomputes A2's tercile edges over the common query set and restricts the "top_tercile" row to the same 490 words the bin analysis and the report use. The paired gap becomes +.069 [.018, .122] on that band (was the common-set +.134); the very-frequent band is unchanged at +.037 [.018, .055] on n=4,883. Both intervals exclude zero, so the H2a verdict (**not supported**) is unchanged. | fixed | `analysis/s41_hypotheses.py`, `results/analysis/hypotheses.csv`. This resolved a real inconsistency: the hypothesis file reported the full common set while the report quoted the per-bin value. |
| D63 | 2026-12-05 | **A local Gradio demo is added (`app/demo.py`), reversing PLAN.md §0 "Dropped on purpose: Gradio demo" at the project's explicit request.** It is an inspection tool over the existing T3 `hi-en` pool (1,190 XQuAD questions × 10,240 paragraphs) and is **read-only**: paragraph vectors load with `cache=False`, a live query never passes `dataset`/`lang` to `encoders.encode`, the cached SIF principal components are checked for existence before `t3_paragraph_matrix` can fit one, and translations for typed questions go to separate files under `data/vectors/demo/mt/`. No row is appended to `results.csv` and no logged number is recomputed. The "Translate query first" toggle reproduces the X2.2 translate-test path with NLLB-600M and is labelled **post-hoc**: it is not part of the frozen comparison and must not be read as one. Tab 2 is a read-only browser over the S43/S45 labelled failures. | post-hoc, no effect on logged numbers | `app/demo_core.py` (logic), `app/demo.py` (UI), `analysis/check_demo_parity.py`, `tests/test_demo_core.py`, README. AGENTS.md §9 is unchanged. |
| D64 | 2026-12-05 | **The demo is accepted only against the logged per-item files, and the residual mismatches are attributed to float32 accumulation order rather than tuned away.** `analysis/check_demo_parity.py` samples 20 XQuAD questions (seed 42) and compares the demo's gold rank with `rank_of_best_gold` for five systems in both toggle modes. Result: `bm25_mt`, `w2v` and `ft` match **20/20 in both modes**. LaBSE matches 18/20 direct and 17/20 translate; mE5 18/20 direct and 20/20 translate. Every mismatch passes the diagnostic: re-scoring the **logged** query vector (`<system>/t3_xquad_hi_query.npy` / `t3_xquad_tt_en_query.npy`) reproduces the logged rank exactly, and the offending rows are near-ties in which the next candidate outscores the gold by 2e-7 to 1.2e-4 cosine. Re-encoding any logged vector changes it by ~3e-7 cosine (all logged vectors re-encode to cos ≈ 0.9999997, paragraphs included), which is enough to reshuffle a tie. CPU and GPU runs show the same pattern, so this is BLAS reduction order, not fp16 and not a logic error. Nothing was relaxed to hide it. | recorded | `analysis/check_demo_parity.py`, `app/demo_core.py`. The 100 unique labelled failures are unchanged: Tab 2 merges the three `failures_*.csv` files with `labelling_worklist.csv` (whose 79 rows are duplicates of those failures) field-wise, giving 100 rows, not 179. |

## Open items (answers to record here)
- Report deadline and format/page limit: **TBD** (S01).
- Which member is A and which is B: **TBD** (PLAN Appendix D).
- GitHub repository URL: **TBD**.

## Environment (2026-11-28)

**B1 is resolved: CUDA works.** `uv run python scripts/check_env.py` prints `torch: 2.14.1+cu130 | CUDA available: True`, and `nvidia-smi` reports `NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, driver 620.73.04`. The nvidia kmods are loaded (`nvidia`, `nvidia_modeset`, `nvidia_uvm`).

The B1 entry below described the card as an RTX 4060 Max-Q from `lspci`; that reading was wrong. `lspci` names `AD107M [GeForce RTX 4050 Max-Q / Mobile]`, so `AGENTS.md` §4 (RTX 4050, 6 GB VRAM) is correct and needs no edit. Every earlier GPU-step result (S14 to S31) was produced CPU-only and is kept as logged; nothing is re-run because of this. New work in the second phase runs on the GPU, and the report's compute table must say which runs were CPU-only.

## Blockers needing a human (recorded 2026-11-18)

| # | Issue | Evidence | Consequence |
|---|---|---|---|
| B1 | **CUDA is unavailable — RESOLVED 2026-11-28, see the section above.** `torch.cuda.is_available()` is `False` and `nvidia-smi` cannot reach the driver. The GPU is an **RTX 4060 Max-Q** (`01:00.0`, AD107M), not the RTX 4050 described in `AGENTS.md` §4. The nvidia kmods are installed and signed for the running kernel `6.14.0-63.fc42.x86_64` (`/lib/modules/6.14.0-63.fc42.x86_64/extra/nvidia/nvidia.ko.xz`, signer `fedora_1775040905_c7a5f636`), but nothing is loaded (`lsmod` has no nvidia entry) and the kernel log shows `nouveau 0000:01:00.0: NVIDIA AD107` binding the device at boot. SecureBoot is enabled and `mokutil --list-enrolled` shows no MOK, so the akmod may be unsigned for this boot chain. | Needs a human: try `sudo modprobe nvidia` and read `dmesg`; if it fails on signature, enroll the akmod MOK (`sudo kmodgenca -a`, `sudo mokutil --import /etc/pki/akmods/certs/public_key.der`, reboot and enroll in the MOK manager) or blacklist `nouveau`. Also update `AGENTS.md` §4 — the hardware line names the wrong GPU. | Every GPU step (S14 to S16, S19 to S31, S39) currently runs CPU-only. PLAN Appendix B heuristics assume fp16 on the 6 GB card, and `AGENTS.md` §4 budgets assume it. No encoder result should be reported as "on GPU" until this is fixed. |
