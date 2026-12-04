# Tuning and second-phase findings (improvement_checklist.md)

This file collects the measured results of every item in `improvement_checklist.md`
(the X-series) and states what each one established. Every number comes from a
file under `results/analysis/` or `results/results.csv`; the source is named with
each item. Nothing here is estimated or assumed.

How to read the entries. Each item lists what was tried, the measured result, and
the decision. The decision is one of:

- **accepted**: a real gain above the noise floor, reported as a `tuned` row.
- **rejected**: the change was tested and not adopted, with the reason.
- **recorded**: a diagnostic or caveat, not a change to any result.
- **no change**: the frozen setting was already optimal, so nothing new is logged.

The three tracks are defined in `docs/DECISIONS.md` D41: `frozen` rows are never
modified, `tuned` rows tune settings on development data only, and `extended`
rows are new components that never enter the family comparison under D07.

## Headline summary

| Item | What it tested | Result | Decision |
|---|---|---|---|
| X1.1 | Retrieval oracle and recall ceilings | T3 hi-en oracle R@1 .744; mE5 R@20 .866 caps a reranker | recorded |
| X1.2 | Gold-paragraph cluster bootstrap | T3 intervals 1.42x wider (max 1.88x) | accepted (method) |
| X1.3 | Paragraph length as an explanation | Length-only baseline .008 vs chance .0001; penalty survives every bucket | recorded |
| X1.4 | Machine-translation quality | opus chrF++ 47.90 XQuAD, 44.36 FLORES | recorded (baseline) |
| X1.5 | Decompose the `ft_ref` advantage | Data and training +.124, alignment method -.029 | recorded |
| X1.6 | Seed variance and noise floor | Effect-size floor 0.018 | recorded (governs all tuning) |
| X1.7 | T3b training-text contamination | 90.6% of relevant passages overlap training text | recorded (caveat) |
| X2.1 | Better translator (NLLB vs opus) | NLLB chrF++ +18.25; T3 `bm25_mt` R@1 .399 to .703 | accepted (tuned) |
| X2.2 | Translate-test for every system | 78 to 83% of the cross-lingual gap closed | accepted (extended) |
| X2.3 | BM25 parameter tuning | Gain is a length artefact, not relevance | rejected |
| X2.4 | Hybrid fusion (RRF and z-score) | +.012 to +.028 over best single; mostly BM25 | accepted (extended) |
| X2.5 | Paragraph chunking | LaBSE .231 to .404; mE5 hurt; static flat | accepted (extended) |
| X3.1 | Static hyperparameter search | Surface flat, inside noise; frozen config already good | no change |
| X3.2 | SIF weight and component tuning | Frozen setting is the dev-selected optimum | no change |
| X3.3 | Better mapping (cleaning, centring, RCSLS) | Dictionary cleaning hurts; RCSLS no help | rejected |
| X3.4 | Late interaction for static vectors | Large T3 gain, length-biased, worse on T3b | accepted for T3 only |
| X3.5 | w2v + ft ensemble | +.035 held-out P@1, two models against one | accepted (extended) |
| X3.6 | Scaling curve | Not run | open |

The single most important number in the whole phase is the **effect-size floor of
0.018** from X1.6. A tuning gain smaller than that is indistinguishable from
retraining noise, so several items below that clear the threshold on paper are
still rejected because the gain does not survive a control.

## Tier 1: free diagnostics

These read the frozen per-item files and change no result.

### X1.1 Oracle and recall ceilings (`x11_oracle_recall.csv`)

The per-query minimum rank over the five main systems is the ceiling any fusion
of them could reach.

| T3 hi-en | R@1 | R@5 | R@20 | R@50 |
|---|---|---|---|---|
| mE5 (best single) | .597 | .776 | .866 | .924 |
| BM25+MT | .399 | .550 | .665 | .725 |
| oracle over the five | **.744** | .882 | .935 | .961 |

Fusion therefore has about .15 of Recall@1 headroom at T3, and any reranker over
mE5 is capped by its R@20 of .866. On T3b MIRACL the oracle R@1 is .900 against
mE5 at .797, and R@10 is .997 against .980, so there is almost nothing left to
gain there. About 51% of T3 queries are ties between the five systems.

### X1.2 Cluster bootstrap for T3 (`x12_cluster_ci.csv`)

The 1,190 questions share 240 gold paragraphs, so resampling questions treats
about five correlated items as independent. Resampling whole gold paragraphs
widens the median T3 interval by 1.42x (maximum 1.88x). Every point estimate is
unchanged; only the interval moves. Example, mE5 hi-en Recall@1: question-level
[.568, .624] becomes gold-paragraph [.547, .643]. T3b is unchanged (ratio 0.99)
because its gold passages are nearly unique, which is the correct behaviour and
not a silent fallback.

### X1.3 Length control (`x13_length_control.csv`, `x13_length_only_baseline.csv`, `x13_crosslingual_by_bucket.csv`)

Gold paragraphs are longer than distractors (Hindi mean 141 versus 92 tokens, D33),
so length could act as a shortcut. Ranking all 10,240 candidates by length alone
scores R@1 = .0084 (longest first) and .0101 (shortest first) against a chance of
.0001, with a median gold rank of about 2,223. That is roughly 80 times chance but
nowhere near any system, so the mismatch does not leak the answer and length stays
a stated caveat rather than an explanation.

The cross-lingual penalty (en-en minus hi-en Recall@1) survives inside every
length bucket: mE5 .29 to .38, LaBSE .18 to .32, w2v .15 to .41, ft .16 to .51. The
length curve is non-monotone and largest for the shortest gold paragraphs (mE5 .602
in [25,75) versus .512 in [250,+)), which points at long-paragraph pooling rather
than a monotone "long documents are harder" story. X2.5 confirms this.

### X1.4 Translation audit (`x14_translation_summary.json`, `x14_t3_translations_labeled.csv`)

opus-mt hi-to-en scores chrF++ **47.90** on the XQuAD questions and **44.36** on
FLORES (median 46.4 and 43.6). These are the baselines X2.1 had to beat. The
reported 14.5% `bm25_mt` failure rate reproduces exactly (172 of 1,190 queries
rank gold beyond 500), and those failures do have worse translations (mean chrF++
37.5 versus 49.4). Deterministic checks find no untranslated Devanagari, no empty
outputs, no truncation and no number loss on the T3 side, and only 41 of 172 (24%)
are attributable to a sense shift. The remaining 128 need human reading and were
left unlabelled rather than guessed.

### X1.5 Decomposing the `ft_ref` advantage (`x15_ft_ref_decomposition.csv`, `x15_seed_leakage.json`)

The report originally called the `ft_ref` minus `ft` gap a corpus-size effect. It
is not, because the two differ in data, training setup and alignment method at
once. Fitting our own Procrustes on the unaligned released wiki vectors separates
the causes.

| system | T1 hi-en P@1 | 95% CI |
|---|---|---|
| `ft` (ours, Procrustes) | .3299 | [.3066, .3553] |
| unaligned wiki + our Procrustes | .4540 | [.4280, .4801] |
| `ft_ref` (released, RCSLS) | .4829 | [.4588, .5076] |

Paired: data and training **+.1241** [.0967, .1509], which is about 81% of the
total +.1529; alignment method **-.0288** [-.0494, -.0075] in `ft_ref`'s favour.
The correct phrasing is "data and training setup", not "corpus size". A leakage
check returns raw cosine top-1 of .373 on the MUSE train dictionary and .545 on the
held-out test dictionary; the test set scores higher, which is the opposite of
leakage, so the `ft_ref` alignment was not fitted on the test pairs.

### X1.6 Seed variance and the effect-size floor (`x16_seed_variance.csv`)

Trained at seeds 43 to 45 and re-scored:

| system | task | metric | seed-42 frozen | spread over seeds 43-45 |
|---|---|---|---|---|
| w2v | T1 | P@1 | .3759 | .0041 |
| ft | T1 | P@1 | .3361 | .0062 |
| w2v | T3 | Recall@1 | .2345 | .0126 |
| ft | T3 | Recall@1 | .2160 | .0059 |

**Effect-size floor 0.018** (the largest spread, ft T1 P@5 at .0178). A tuning gain
below about .02 at T1 or .01 at T3 is not distinguishable from retraining noise.
This number governs every accepted-versus-rejected call below. It also shows the
frozen static rows are a draw from this distribution, not a fixed reference.

### X1.7 T3b contamination (`x17_t3b_overlap.json`)

Using the S28 8-token shingle rule, **81.0%** of the 20,734 T3b pool passages and
**90.6%** of the 734 judged-relevant ones share a shingle with the static training
text. The control is what makes this interpretable: 2,000 held-out `distractor`-shard
paragraphs score **24.0%**, so the MIRACL figure is contamination rather than
ordinary shared phrasing. The relevant rate bounds how much of a T3b score could be
memorised text. Handled by a footnote and a limitations sentence, not by retraining,
because removal is by article title and every system would lose a different amount.
T3 itself is unaffected: its pool comes from the disjoint `distractor` shard.

## Tier 2: T3 interventions

### X2.1 NLLB-200 replaces opus-mt (`x21_mt_model_choice.csv`)

| model | FLORES dev | FLORES devtest | XQuAD |
|---|---|---|---|
| opus-mt (frozen) | 44.93 | 43.82 | 47.90 |
| NLLB-200-distilled-600M | **63.18** | **62.44** | **66.31** |

Selected on FLORES dev only (D42). The gain holds on devtest (+18.62) and
independently on XQuAD (+18.41), and only 2.5% of NLLB's XQuAD translations are
identical to opus's, so it is a different model and not a near-copy. On T3 hi-en
the effect is large: `bm25_mt-nllb` reaches Recall@1 **.703** against .399 for the
opus baseline, so a purely lexical retriever now beats mE5 (.597). The gap to the
BM25 en-en ceiling (.835) is .132. NLLB is CC-BY-NC-4.0, which must appear in the
limitations.

### X2.2 Translate-test (`results/results.csv`, setting `hi-en_tt`)

Machine-translating the Hindi query and searching the English pool, with Procrustes
skipped automatically because both sides are then English:

| system | hi-en direct | hi-en translate-test | en-en ceiling | gap closed |
|---|---|---|---|---|
| w2v | .234 | **.446** | .499 | 80% |
| ft | .216 | **.458** | .523 | 79% |
| LaBSE | .231 | **.440** | .485 | 83% |
| mE5 | .597 | **.844** | .913 | 78% |

Every system recovers about 80% of its own en-en ceiling by moving the query
through MT, so the cross-lingual penalty is mostly a query-side problem, which
reframes X1.3. It also collapses the static-versus-pretrained difference: the three
static and LaBSE rows land inside a .018 band and only mE5 separates. Because this
is an `extended` row, the gap analysis reports it separately (`gaps_translate_test.csv`)
and never pools it into the H1 verdict.

### X2.3 BM25 tuning, rejected (`x23_bm25_grid.csv`, `x23_bm25_tuning.csv`, `x23_length_diagnostic_en_en.csv`)

A 48-configuration cross-fit grid (2 folds, `k1` in {0.9, 1.2, 1.5, 2.0}, `b` in
{0.25, 0.35, 0.5, 0.65, 0.75, 0.9}, with and without 24 Hindi function words) chose
the **lowest** `b` in every fold (b=0.35 for en-en, 0.25 for hi-hi) and lifted
pooled Recall@1 from .835 to .853 (en-en) and from .804 to .840 (hi-hi). That is
above the 0.018 floor, so it needed checking, and it failed the check. Lowering `b`
weakens length normalisation, and D33 says gold paragraphs are longer than
distractors:

| b | overall R@1 | gold [25,75) | [250,+) |
|---|---|---|---|
| 0.35 (tuned) | .856 | .761 | .878 |
| 0.75 (frozen) | .839 | **.832** | .634 |

Within the shortest gold bucket, where a length bonus cannot apply, the frozen
`b=0.75` is clearly better (.832 versus .761), and the whole tuned advantage sits
in the long buckets. The gain is a length artefact of the pool design, so the tuned
configuration is **rejected** and no `bm25-tuned` rows are logged. What does stand
is `rankers.BM25Corpus`, a numpy rewrite of the same ATIRE formula: 23x faster
(1.2 s versus 27.3 s per matrix), bit-identical to `rank_bm25` (maximum difference
0.0, pinned in a test), and it reproduces the frozen en-en .835294 exactly.

### X2.4 Hybrid fusion (`x24_fusion.csv`, `x24_fusion_summary.csv`)

Three components per system over the same pool: direct dense, translate-test dense,
and BM25 over NLLB translations (.703). Cross-fitted on two folds so every query is
scored by parameters that never saw it.

| system | direct | translate-test | BM25 | best single | z-score fusion | gain | oracle |
|---|---|---|---|---|---|---|---|
| mE5 | .597 | .844 | .703 | .844 | **.871** | +.028 | .906 |
| LaBSE | .231 | .440 | .703 | .703 | **.729** | +.025 | .764 |
| ft | .216 | .458 | .703 | .703 | **.715** | +.012 | .756 |
| w2v | .234 | .446 | .703 | .703 | **.720** | +.017 | .755 |

Read carefully: fusion reaches 95 to 96% of the per-query oracle, but the gain over
the best single component is only .012 to .028, and for LaBSE, ft and w2v the best
single component is BM25, so their fusion is "BM25 plus a little dense signal".
Only mE5 has a dense component that beats BM25. RRF is much worse everywhere
(.544 to .841) and always chose its smallest `k`. Fusion does **not** narrow the
family gap, because BM25 contributes equally to all four systems and cancels out of
the difference.

### X2.5 Paragraph chunking (`x25_chunking.csv`; static and mE5 rows in D48)

Splitting paragraphs into sentence windows and scoring by the best window:

| system | whole paragraph | best chunked | note |
|---|---|---|---|
| LaBSE | .231 | **.404** | 1-sentence chunks at `max_len` 512 |
| mE5 | **.597** | .551 | chunking hurts; already paragraph-trained |
| w2v | .234 | .244 | no meaningful gain |
| ft | .216 | .249 | no meaningful gain |

The cause is pooling, not truncation, and this is ruled out three ways: raising
LaBSE's `max_len` from 256 to 512 with whole paragraphs leaves Recall@1 *exactly*
unchanged (.2311 both times) while chunking at 512 lifts it to .404; LaBSE truncates
only 3.1% of paragraphs, far too few to explain the collapse; and chunking repairs
exactly the long buckets that failed ([175,250): .039 to .302, [250,+): .049 to
.488). So chunking is a repair for one encoder, not a general improvement. As an
`extended` row it never enters the family comparison.

## Tier 3: static family

### X3.1 Hyperparameter search, no change (`x31_search_w2v.csv`)

Eleven configurations were scored before the surface closed. The full range across
all of them is **.0223 selection and .0246 held-out P@1**, and the selection-to-
held-out correlation is only +.63, so neither column separates the configurations
by more than the 0.018 floor. Two stable facts came out. More epochs is monotonically
worse (held-out .5328 for 5 epochs, .5297 for 10, .5251 for 20), so the frozen
5-epoch setting is already at the good end. And the selection winner
(`epochs10_min_count3`) scores .5250 on selection but .5297 held-out, below the
frozen config's .5328, so it is a noise tie-break that does not survive. The frozen
config stays; no tuned static system is added. fastText was never searched (the
`sample` stage crashed on a missing key, now fixed but unrun), so its config is
carried forward untuned and unverified.

### X3.2 SIF tuning, no change (`x32_sif_grid_ft.csv`, `x32_sif_grid_w2v.csv`)

Grid over `a` in {1e-1 through 1e-5} and components {0, 1, 2, 3}, selected on
FLORES dev and reported on devtest. Both systems select **components=1, a=1e-3**,
exactly the frozen default, with dev and devtest agreeing to within .014. The
surface is a sharp peak in `a` (.848 at 1e-3 versus .731 at 1e-2 and .786 at 1e-4)
and flat in the component count (.848, .844, .842 for one, two, three). So the SIF
smoothing constant is a real hyperparameter that a coarse grid would miss, while
extra anisotropy removal is not. No tuned row is added because the default wins.

### X3.3 Better mapping, rejected (`x33_mapping_w2v.csv`, `x33_mapping_ft.csv`, `x33_dictionary_confound_ft.csv`)

Dictionary cleaning was the first suggestion, on the strength of D25's claim that
one-to-one pairs lift seed accuracy from .326 to .665. Under the proper
cross-validation protocol it makes T1 **worse**: cleaning hi-en from 7,894 usable
pairs down to 1,773 drops selection P@1 from .4919 to .4149 and held-out from .4846
to .4119. The D25 improvement was selection bias, because D25 compared two pair sets
under two fits. Holding the mapping fixed shows it directly: with one map fitted on
all 7,894 pairs, top-1 is .4090 on the one-to-one subset and .3063 on the ambiguous
subset, so one-to-one pairs were always easier. A map fitted on only the 1,792
one-to-one pairs scores .6959 on those same pairs but only .2579 over all 7,894 and
.1293 on the ambiguous ones, against .3296 for the map fitted on everything. Cleaning
throws away three quarters of the supervision to optimise the easy quarter.

The other variants move the number by less than the noise floor. On w2v, centring
lifts held-out P@1 from .5297 (frozen) to .5338 and iterative refinement to .5359,
and on ft the best row is the frozen map at `csls_k=20` (.4857 against .4846 at
`csls_k=10`). Every one of these is a change of at most +.006, well inside the
0.018 floor, and none of them justifies replacing a pre-registered map with a
longer, less transparent fitting procedure. **Dictionary cleaning and the centring,
refinement and RCSLS variants are all rejected; the frozen Procrustes row is
unchanged.**

### X3.4 Late interaction, T3 only (`x34_late_ft_hi-en.csv`, `x34_late_w2v_hi-en.csv`, `x34_late_ft_t3b_hi-hi.csv`)

ColBERT-style scoring, `sum_i idf(q_i) * max_j cos(q_i, d_j)`, over static vectors.

| setting | ft SIF to late | w2v SIF to late |
|---|---|---|
| T3 hi-en | .216 to **.408** (+.192) | .234 to **.324** (+.089) |
| T3 hi-hi | .426 to **.645** (+.219) | .421 to **.609** |

On T3 this roughly doubles static paragraph retrieval, and the gain is **larger in
the monolingual control** (.219 versus .192), so it is a property of single-vector
retrieval in general rather than of translation. But on T3b MIRACL the same scoring
is clearly worse: ft Recall@10 .754 to .606 and MRR@10 .527 to .393, w2v .731 to
.580 and .507 to .371. The cause is a max-pooling length bias, measured not assumed:
score-to-length correlation +.471 per query, 70% of top-1 picks in the longest
decile, top-1 documents averaging 486 tokens against gold's 111, and dropping
documents over 400 tokens lifts R@1 from .2886 to .3314. Dividing by length or
switching to the mean collapses retrieval to near zero, so the bias is intrinsic.
**Report late interaction for T3 only, with the caveat, never as a general
improvement.**

### X3.5 w2v + ft ensemble (`x35_ensemble.csv`, `x35_ensemble_summary.json`)

Averaging the two static CSLS similarity matrices, with the weight selected on CV
folds 1 to 4 and fold 5 held out:

| weight on w2v | held-out fold-5 P@1 |
|---|---|
| 1.0 (w2v alone) | .5400 |
| **0.5 (selected)** | **.5748** [.5461, .6055] |
| 0.0 (ft alone) | .4887 |

The curve is a smooth interior peak at 0.5, not a grid-edge artefact. Ensembling
beats the better single model by **+.0348**, well outside the 0.018 floor. The
logged value is the held-out number, never the selection score. The label matters:
this is **two static models against one pretrained system**, a model class and not
extra data, so it does not license the claim that static embeddings close the gap to
LaBSE or mE5.

### X3.6 Scaling curve, open

Training on 10%, 25%, 50% and 100% of the token file, to test the corpus-size
explanation directly, was not run. `analysis/x36_scaling_curve.py` exists but has
no results. This is the one item that would separate corpus size from training setup
for the static family, which X1.5 could not.

## What the tuning changed for the hypotheses

The four verdicts (H1, H2a, H2b, H3) are computed only from the frozen rows of the
four D07-eligible systems, `w2v, ft, labse, me5`. Every `tuned` and `extended` row
above is deliberately outside that comparison (D41), so no verdict moves because of
the tuning. The tuning's role was explanatory, not justificatory, and it produced
three things that refine the report's causal story:

1. **The cross-lingual penalty is query-side, not representation-side (X2.2).** It
   was previously read as a representation gap that survived every length bucket
   (X1.3). Translate-test shows every system closing about 80% of its own en-en gap,
   which reframes that finding.
2. **LaBSE's paragraph collapse is pooling (X2.5), not truncation.** This directly
   qualifies D37, which had recorded the collapse as "accepted as a finding". The
   better sentence is that mean pooling over long paragraphs destroys the signal
   and sentence chunking recovers most of it (.404).
3. **The static family has real capacity that single-vector retrieval hides
   (X2.5 static, X3.4, X3.5).** Late interaction and ensembling both show material
   gains, so the static weakness is partly a retrieval-method limitation, but none
   of them closes the family gap, which H1 depends on.

Two negative results are worth keeping in the report because they prevent future
effort: BM25 tuning buys a length artefact (X2.3), and dictionary cleaning makes the
Procrustes map worse (X3.3). Both were gains that cleared the noise floor on paper
and failed a control.

## Caveats that follow from this phase

- **Contamination.** T3b's pool overlaps the static training text by 81% overall and
  90.6% on the relevant passages (X1.7); the pretrained encoders also saw
  Wikipedia-derived data, so no T3b system is clean.
- **Licences.** NLLB-200 is CC-BY-NC-4.0, non-commercial; it is used only for the
  tuned translator and its status is stated in the limitations.
- **Distance from frozen.** The tuned and extended rows are not on the same static
  vectors as the frozen rows in all cases (the vectors were rebuilt on 2026-11-20,
  D09), so a tuned-versus-frozen static delta is computed against a re-run of the
  frozen configuration, not against the 2026-11-19 rows.
- **Two models versus one.** The X3.5 ensemble and the X2.4 fusion use more
  inference-time compute than a single system, which the report must state wherever
  their numbers appear.

## Source files

All under `results/analysis/` unless noted: `x11_oracle_recall.csv`,
`x12_cluster_ci.csv`, `x13_*.csv`, `x14_*.csv`, `x14_translation_summary.json`,
`x15_*.csv`, `x15_seed_leakage.json`, `x16_*.csv`, `x17_t3b_overlap.json`,
`x21_*.csv`, `x23_*.csv`, `x24_*.csv`, `x25_chunking*.csv`, `x31_search_w2v.csv`,
`x32_*.csv`, `x33_*.csv`, `x34_*.csv`, `x35_*.csv`; plus `results/results.csv` for
the `hi-en_tt` and `bm25_mt-nllb` rows. The narrative record is in
`docs/DECISIONS.md` under D41 to D49 and the X2.1 to X3.5 sections. The mid-point
numbers these analyses read are in `docs/RESULTS.md`.
