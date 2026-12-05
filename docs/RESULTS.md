# Results

Generated from `results/results.csv`; every number below comes from a completed
run in this repository. Regenerate any table with:

```
uv run python scripts/make_table.py --task t2_flores
```

95% percentile-bootstrap CIs (1,000 resamples over queries, seed 42).

## Checkpoint 1 (S18): T2 FLORES-200, 2,009 pairs

Cosine similarity over L2-normalized vectors. `bm25_mt` = opus-mt hi→en
translation of the Hindi query followed by English BM25 (`k1=1.5`, `b=0.75`),
so it is defined for `hi-en` only.

| system | hi-en Acc@1 | hi-en MRR | hi-en Recall@5 | en-hi Acc@1 | en-hi MRR | en-hi Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_mt | 0.958 [0.950, 0.967] | 0.969 [0.962, 0.975] | 0.982 [0.977, 0.987] | - | - | - |
| labse | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| me5 | 0.999 [0.997, 1.000] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] |
| muril | 0.971 [0.963, 0.978] | 0.981 [0.975, 0.986] | 0.992 [0.988, 0.996] | 0.895 [0.882, 0.909] | 0.926 [0.916, 0.936] | 0.965 [0.957, 0.973] |

All runs: `n_items` = 2,009, `n_excluded` = 0, 0 truncated inputs (FLORES
sentences are well inside LaBSE's 256 and mE5/MuRIL's 512 token limits).

```
_bm25_mt: n=2009, excluded=0; labse: n=2009, excluded=0; me5: n=2009, excluded=0; muril: n=2009, excluded=0_
```

### What these numbers show, and what they do not

- **T2 is close to ceiling for the sentence-trained encoders**, and LaBSE is at
  exactly 1.000 in both directions (2,009/2,009). T2 therefore has very little
  headroom to show a static-vs-pretrained gap: this matters for H1, which
  predicts the gap to *widen* with granularity, and will be discussed honestly
  in the report rather than hidden.
- **The 1.000 is not a bug.** Checked directly: gold-pair cosine is 0.855 on
  average versus 0.509 for the best non-gold candidate, the smallest margin over
  all 2,009 queries is 0.080, and a random-pairing control collapses to
  Acc@1 = 0.0005 (chance). Rows are verified to be aligned in both directions.
- **MuRIL (control) is much stronger than the plan anticipated.** PLAN S16 and
  Appendix B expect MuRIL to be "markedly worse"/"far below LaBSE" because it was
  not trained for sentence similarity; it reaches 0.971 hi-en and 0.895 en-hi.
  The plan says not to "fix" a control, so it is left as is and recorded in
  `docs/DECISIONS.md` (D16). It remains a control and is never eligible to be
  "best pretrained" (D07).
- **`bm25_mt` at 0.958 is a strong lexical baseline.** Its translations were
  spot-checked on eight sentences: fluent on the majority, with clear errors on
  named entities and rare words (`Gripen` → "Grippen", `हिमस्खलन` → "Snowflone",
  `उपसंस्कृति` → "sub-oxidment"). That error rate is part of the baseline and
  will be reported as a limitation.
- **In-distribution caveat (AGENTS.md §9.6):** LaBSE was trained on translation
  pairs and mE5 on retrieval/QA data, so FLORES is in-distribution for them.
  These numbers may be optimistic and are not evidence of a general advantage.

### Reproduce

```
uv run python scripts/run_eval.py --task t2_flores --system labse
uv run python scripts/run_eval.py --task t2_flores --system me5
uv run python scripts/run_eval.py --task t2_flores --system muril
uv run python scripts/run_eval.py --task t2_flores --system bm25_mt --settings hi-en
uv run python scripts/make_table.py --task t2_flores
```

## Checkpoint 2 (S26): T1 and T2 with every system

T1 primary view = **common query set, CSLS (k=10)**. Every system is scored on the
same 98,069-word Hindi / 112,703-word English candidate pool (S20), so the numbers
are directly comparable (`AGENTS.md` §9.2). The common set keeps only MUSE test
queries that every static system can embed and that have at least one gold
translation in the shared candidate pool: 1,458 of 1,493 for `hi-en`, 1,416 of
1,500 for `en-hi`. Excluded queries are counted, never dropped silently.

### T1 bilingual lexicon induction (MUSE, P@1 / P@5)

| system | hi-en P@1 | hi-en P@5 | en-hi P@1 | en-hi P@5 | hi-en_cvfreq P@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| w2v | 0.376 [0.351, 0.402] | 0.547 [0.521, 0.575] | 0.345 [0.320, 0.370] | 0.556 [0.531, 0.583] | 0.528 [0.514, 0.543] |
| ft | 0.336 [0.311, 0.360] | 0.499 [0.473, 0.523] | 0.310 [0.286, 0.336] | 0.523 [0.496, 0.547] | 0.490 [0.476, 0.504] |
| ft_ref (control) | 0.483 [0.459, 0.508] | 0.695 [0.672, 0.719] | 0.480 [0.455, 0.504] | 0.702 [0.677, 0.728] | 0.726 [0.714, 0.739] |
| labse | 0.510 [0.484, 0.536] | 0.735 [0.711, 0.755] | 0.456 [0.431, 0.480] | 0.720 [0.696, 0.743] | 0.566 [0.553, 0.580] |
| me5 | 0.337 [0.311, 0.361] | 0.577 [0.551, 0.601] | 0.355 [0.331, 0.382] | 0.584 [0.560, 0.611] | 0.471 [0.457, 0.486] |
| muril (control) | 0.276 [0.254, 0.299] | 0.385 [0.360, 0.409] | 0.293 [0.268, 0.316] | 0.434 [0.407, 0.460] | 0.453 [0.440, 0.468] |

`hi-en_cvfreq` is the S24 band: 5-fold cross-validation over the 5,000 MUSE
**train** words, so these are genuinely high-frequency words and no mapping ever
saw the query it scored. n = 4,883 queries, 51 excluded. The test words are ranks
5,000 to 6,500 and are therefore relatively rare, which is why the same systems
score much higher here.

### T1 secondary view: coverage over the full test dictionary

Same runs, but every MUSE test entry is scored and a query that cannot be
embedded or matched is counted **wrong** (PLAN S22). This shows what the
common-set restriction costs; it is not the primary comparison.

| system | hi-en_cov P@1 | en-hi_cov P@1 |
| --- | ---: | ---: |
| w2v | 0.367 [0.343, 0.392] | 0.325 [0.301, 0.350] |
| ft | 0.328 [0.304, 0.352] | 0.293 [0.269, 0.316] |
| ft_ref (control) | 0.472 [0.446, 0.496] | 0.453 [0.427, 0.477] |
| labse | 0.498 [0.473, 0.522] | 0.431 [0.404, 0.455] |
| me5 | 0.329 [0.305, 0.351] | 0.335 [0.311, 0.358] |
| muril (control) | 0.269 [0.246, 0.292] | 0.277 [0.253, 0.299] |

n = 1,493 (`hi-en`) and 1,500 (`en-hi`), `n_excluded` = 0 by construction. The
cost of the common-set filter is small for every system (at most 0.023 P@1,
`muril` `en-hi`), so the primary table is not flattering anyone.

### T2 FLORES-200 with the static systems added (2,009 pairs)

| system | hi-en Acc@1 | hi-en MRR | hi-en Recall@5 | en-hi Acc@1 | en-hi MRR | en-hi Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_mt | 0.958 [0.950, 0.967] | 0.969 [0.962, 0.975] | 0.982 [0.977, 0.987] | - | - | - |
| w2v | 0.893 [0.881, 0.907] | 0.925 [0.916, 0.936] | 0.964 [0.956, 0.972] | 0.823 [0.806, 0.840] | 0.876 [0.864, 0.888] | 0.941 [0.931, 0.951] |
| ft | 0.892 [0.880, 0.906] | 0.925 [0.916, 0.935] | 0.967 [0.959, 0.975] | 0.836 [0.822, 0.853] | 0.883 [0.872, 0.895] | 0.942 [0.931, 0.951] |
| ft_ref (control) | 0.941 [0.931, 0.952] | 0.962 [0.954, 0.969] | 0.985 [0.980, 0.990] | 0.893 [0.880, 0.907] | 0.933 [0.924, 0.941] | 0.980 [0.974, 0.986] |
| labse | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| me5 | 0.999 [0.997, 1.000] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] |
| muril (control) | 0.971 [0.963, 0.978] | 0.981 [0.975, 0.986] | 0.992 [0.988, 0.996] | 0.895 [0.882, 0.909] | 0.926 [0.916, 0.936] | 0.965 [0.957, 0.973] |

Ablation (`hi-en`, plain average instead of SIF, no PC removal): `w2v`
Acc@1 = 0.451 [0.431, 0.472], `ft` 0.417 [0.395, 0.440].

### What these numbers show, and what they do not

- **The static T2 result is real, and it was checked rather than assumed.** SIF
  composition with PC removal puts `w2v` at 0.893 Acc@1 `hi-en`; the plain
  average on the same vectors gives 0.451. Three controls were run before this
  was logged: (1) shuffled gold labels give Acc@1 = 0.000000 (chance 0.000498);
  (2) dropping the Procrustes mapping, so Hindi queries stay in Hindi space,
  gives 0.0010; (3) random vectors give 0.0000. The ablation ladder is plain
  average 0.4515 → SIF weights without PC 0.7616 → SIF with PC 0.8935. The
  principal component is nearly the same direction in both spaces
  (`cos(pc_hi, pc_en) = 0.978`), which is what makes its removal a *shared*
  transformation rather than a language-specific one.
- **Why PC removal helps so much here.** The first component of Wikipedia text
  is a "common word" direction present in both languages. Removing it before
  comparing a Hindi query with English candidates strips a large shared offset
  that would otherwise dominate cosine similarity for every pair. This is exactly
  the mechanism Arora et al. describe, and it is an observation about *this*
  setting, not a general claim.
- **This does not rescue the static systems on T1.** The same systems stay at
  0.336 to 0.376 P@1 on word-level induction, far below `ft_ref` (0.483) and
  LaBSE (0.510). Word-level and sentence-level behaviour diverge sharply, which
  is the point of running all three granularities.
- **H1's predicted ordering already looks wrong at T1 vs T2.** Using the
  pre-registered rule (best static = highest T2 `hi-en` MRR in {`w2v`, `ft`};
  best pretrained = highest in {`labse`, `me5`}), the best static is `w2v`
  (MRR 0.9253, narrowly over `ft` at 0.9248) and the best pretrained is LaBSE
  (1.000). The T1 gap is 0.510 − 0.376 = **0.134** while the T2 gap is
  1.000 − 0.925 = **0.075**. H1 predicts gap(T1) < gap(T2) < gap(T3); the first
  inequality is already reversed. **No verdict is issued here** — that is S34's
  job, with paired bootstrap CIs over the same queries — but the report must not
  be written as if H1 were on track.
- **`ft` does not beat `w2v` on T1**, contrary to H2's second clause: 0.336 vs
  0.376 (`hi-en`), 0.490 vs 0.528 (`cvfreq`). The fastText advantage has to be
  tested on the *inflected subset* before anything is claimed (S36), not on the
  aggregate.
- **The Hindi corpus is the binding constraint.** It yields 140,590 vocabulary
  types against English's 147,988, and the shared pool is 98,069 Hindi words.
  `ft_ref`, trained on a much larger corpus, beats both our systems on T1 as
  expected. **X1.5 measured what that comparison actually contains, and it is not
  a corpus-size effect**: fitting our own Procrustes on the *unaligned* released
  wiki vectors (same data and training as `ft_ref`, no released alignment) gives
  T1 `hi-en` P@1 = 0.4540 against `ft_ref` 0.4829 and our `ft` 0.3299. Data and
  training setup account for +0.1241 [0.0967, 0.1509], i.e. 81% of the +0.1529
  total gap, and the alignment method (released RCSLS versus our Procrustes) for
  the remaining −0.0288 [−0.0494, −0.0075]. Corpus size is therefore still
  confounded with training setup and is not isolated by this comparison; the
  scaling curve (X3.6) is the experiment that would isolate it. Until then the
  report must say "data and training setup", not "corpus size"
  (`docs/DECISIONS.md`, X1.5; `results/analysis/x15_ft_ref_decomposition.csv`).

### Scope review against the pre-registered cut list (Appendix C)

Every step in the "never cut" list is complete or on track: T1 to T3 for `w2v`, `ft`,
`labse`, `me5` and `bm25_mt` (T3 pending S27 to S31, which is next), the failure taxonomy
(S43 to S45), the H1 gap analysis (S34) and the H3 shuffling analysis (S39) all remain in
scope. Nothing has been cut yet. The optional items still open are `ft_cc`, S33 MIRACL,
S42 A7 and the chunked-LaBSE ablation; none is blocking. `S24` — the item the cut list
would drop fourth — was completed, so H2's frequent-word clause uses the real
cross-validated band rather than the top-tercile fallback.

### Reproduce

```
uv run python scripts/run_eval.py --task t1_bli --system w2v
uv run python scripts/run_eval.py --task t1_bli --system ft
uv run python scripts/run_eval.py --task t1_bli --system ft_ref
uv run python scripts/run_eval.py --task t1_bli --system labse
uv run python scripts/run_eval.py --task t1_bli --system me5
uv run python scripts/run_eval.py --task t1_bli --system muril
uv run python scripts/run_eval.py --task t1_bli --system w2v --coverage-only   # S22 secondary view
uv run python scripts/run_eval.py --task t1_bli --system w2v --cvfreq          # S24 band
uv run python scripts/run_eval.py --task t2_flores --system w2v
uv run python scripts/run_eval.py --task t2_flores --system ft
uv run python scripts/run_eval.py --task t2_flores --system ft_ref
uv run python scripts/run_eval.py --task t2_flores --system w2v --ablation     # plain average
uv run python scripts/make_table.py --task t1_bli --settings hi-en en-hi hi-en_cvfreq --metrics P@1 P@5
```

## Checkpoint 3 (S32): T3 and T3b, all systems

T3 is Hindi question to English paragraph retrieval on XQuAD: 1,190 questions
over a pool of **240 XQuAD paragraphs plus 10,000 Wikipedia distractors** from
the disjoint `distractor` shard (10,240 candidates). Paragraphs are scored by
cosine on L2-normalized vectors. `pool_hi` and `pool_en` are the same design in
each language, and a gold paragraph keeps the same `pid` in both, which is what
lets a Hindi question be scored against English paragraphs.

Common pool size means chance Recall@1 is 1/10,240 ≈ 0.0001 for every system.
Metrics are Recall@1, Recall@5 and MRR with 95% bootstrap CIs (1,190 queries).

### T3 XQuAD (recall@1 / recall@5 / MRR)

| system | hi-en R@1 | hi-en R@5 | hi-en MRR | hi-hi R@1 | hi-hi R@5 | en-hi R@1 | en-hi R@5 | en-en R@1 | en-en R@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | - | - | - | 0.804 | 0.908 | - | - | 0.835 | 0.924 |
| bm25_mt | 0.399 | 0.550 | 0.471 | - | - | - | - | - | - |
| w2v | 0.234 | 0.386 | 0.311 | 0.421 | 0.605 | 0.139 | 0.267 | 0.499 | 0.697 |
| ft | 0.216 | 0.386 | 0.301 | 0.426 | 0.613 | 0.129 | 0.262 | 0.523 | 0.702 |
| ft_ref (control) | 0.244 | 0.456 | 0.345 | 0.508 | 0.697 | 0.277 | 0.478 | 0.564 | 0.743 |
| labse | 0.231 | 0.369 | 0.299 | 0.445 | 0.630 | 0.480 | 0.655 | 0.485 | 0.668 |
| me5 | **0.597** | **0.776** | **0.680** | **0.801** | **0.918** | **0.736** | **0.898** | **0.913** | **0.974** |
| muril (control) | 0.098 | 0.192 | 0.151 | 0.229 | 0.414 | 0.004 | 0.024 | 0.295 | 0.486 |

Every cell has a CI in `results/results.csv`; the widest is ±0.03 at these n.
Full CIs: `uv run python scripts/make_table.py --task t3_xquad`.

Plain-average ablation on `hi-en` (no SIF weights, no PC removal): `w2v`
R@1 = 0.089 [0.073, 0.106], `ft` 0.077 [0.062, 0.092] — the SIF composition is
doing real work (0.234 / 0.216 vs 0.089 / 0.077).

### T3b MIRACL-hi dev (optional, S33): monolingual Hindi

Pool: all 734 judged-relevant passages of the 350 dev queries plus a seeded
sample of 20,000 passages from the 506,264-passage Hindi corpus (20,734
candidates). Monolingual, so no Procrustes mapping is involved. MRR@10 and
Recall@10 are the MIRACL cut-offs; a rank below 10 contributes 0 to MRR@10.

| system | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| bm25 | 0.662 [0.618, 0.704] | 0.834 [0.791, 0.871] |
| w2v | 0.507 [0.464, 0.553] | 0.731 [0.680, 0.777] |
| ft | 0.527 [0.483, 0.571] | 0.754 [0.709, 0.797] |
| labse | 0.416 [0.373, 0.461] | 0.666 [0.617, 0.717] |
| me5 | **0.867** [0.836, 0.895] | **0.980** [0.963, 0.994] |
| muril (control) | 0.296 [0.254, 0.337] | 0.477 [0.420, 0.529] |

### What these numbers show, and what they do not

- **mE5 is the strongest system at paragraph granularity, in every T3 setting
  and on MIRACL.** Its `en-en` Recall@5 = 0.974 clears the S30 sanity bar
  (0.85) comfortably, and `hi-en` (0.776) is below `en-en` as the plan expected.
  `hi-hi` at 0.918 is essentially at the monolingual BM25 level (0.908).
- **LaBSE collapses on paragraph retrieval but not because of an indexing bug.**
  On the 240 gold paragraphs alone, LaBSE `en-en` Recall@1 is 0.730 — it ranks
  correctly. With 10,000 distractors it drops to 0.485. The reason is the
  similarity structure, not misalignment: its mean cosine to the best gold
  paragraph is 0.386 versus 0.112 to sampled distractors, but the whole score
  matrix sits in a narrow band (mean 0.103, sd 0.073) with a top-1 margin of
  0.041, so a distractor that happens to be topically close overtakes the gold.
  A shuffled-gold control on the same vectors gives Recall@1 = 0.0008 against a
  chance level of 0.0001, which rules out a row-alignment error. LaBSE was
  trained for sentence translation; a Wikipedia paragraph is far outside that.
- **The static systems are weak at paragraph level, as the plan anticipated.**
  `w2v` `hi-en` Recall@1 is 0.234 and `ft` 0.216, below `bm25_mt` (0.399), while
  the same vectors reach 0.893 / 0.892 Acc@1 on T2 sentences. Long-paragraph
  averaging dilutes the signal; that is a finding, and the plain-average
  ablation shows the SIF composition is still worth 0.15 Recall@1 rather than
  nothing.
- **Truncation is a real, measured confound for LaBSE on T3.** With the 256-token
  LaBSE limit, 7.26% of Hindi pool paragraphs are truncated versus 3.11% of
  English ones (mE5 at 512 tokens truncates 0.06%; MuRIL 0.06%). Hindi
  tokenizes into more pieces than English, so the Hindi pool is cut more often —
  exactly the effect `AGENTS.md` §10.3 asks to be measured and discussed. LaBSE
  `hi-hi` (0.445) still beats `hi-en` (0.231), so truncation alone does not
  explain the cross-lingual result, but it cannot be separated from it here.
- **`muril` is a control and behaves like one.** It was not trained for
  retrieval; `en-hi` at 0.004 Recall@1 is near chance and its mean-pooled
  vectors are nearly collinear across the pool (mean pairwise cosine 0.993).
  It is never eligible to be "best pretrained" (D07).
- **MIRACL vs XQuAD disagree about the static systems, in the same direction as
  the competence story.** On monolingual Hindi MIRACL, `w2v` (0.507) and `ft`
  (0.527) beat LaBSE (0.416) and come close to BM25 (0.662) — Hindi-in-Hindi
  retrieval needs no cross-lingual alignment, so the aligned static vectors are
  not handicapped by a Procrustes map. LaBSE again underperforms on passages.
- **mE5 has seen MIRACL training data** (the plan's caveat, `AGENTS.md` §9.6):
  its T3b number may be optimistic and must be reported with that caveat, not
  as evidence of a general advantage.

### Freeze (S32)

The T1, T2, T3 and T3b numbers above are the mid-point experiment set and are
now the `frozen` track: **they are never modified.** They remain the reference
rows the analyses (S34 to S45) read, and the D07 selection rule is applied to
them. `ft_cc`, the chunked-LaBSE ablation and S42 A7 were not run before the
freeze.

D41 opened a **second phase** after these numbers were seen. Tuning is allowed,
but a re-run under different settings is a new `tuned` row in its own
`results/per_item/<task>__<system>-<tag>__<setting>.csv` file, and a new
component or system class is an `extended` row in separate tables. Neither
overwrites a frozen row. See `docs/DECISIONS.md` D41–D46.

### Reproduce

```
uv run python scripts/build_t3_pool.py                          # S28 pools
uv run python scripts/run_eval.py --task t3_xquad --system bm25 --settings en-en hi-hi
uv run python scripts/run_eval.py --task t3_xquad --system bm25_mt --settings hi-en
uv run python scripts/run_eval.py --task t3_xquad --system labse      # all four settings
uv run python scripts/run_eval.py --task t3_xquad --system me5
uv run python scripts/run_eval.py --task t3_xquad --system muril
uv run python scripts/run_eval.py --task t3_xquad --system w2v
uv run python scripts/run_eval.py --task t3_xquad --system ft
uv run python scripts/run_eval.py --task t3_xquad --system ft_ref
uv run python scripts/run_eval.py --task t3_xquad --system w2v --settings hi-en --ablation
uv run python scripts/download_data.py --groups miracl          # S33
uv run python scripts/run_eval.py --task t3b_miracl --system me5
uv run python scripts/make_table.py --task t3_xquad
uv run python scripts/make_table.py --task t3b_miracl
```


## Second phase, Tier 1 diagnostics (2026-11-28)

Free analyses computed from the frozen per-item files; no retrieval was re-run,
so none of these can change a frozen number. Full detail in
`docs/DECISIONS.md` (X1.5, X1.6, X1.7) and `results/analysis/`.

### Oracle and the ceiling for fusion (X1.1)

The per-query minimum rank over {`me5`, `bm25_mt`, `labse`, `w2v`, `ft`} is the
best any fusion of these five could do.

| T3 `hi-en` | R@1 | R@5 | R@10 | R@20 | R@50 | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `me5` (best single) | 0.597 | 0.776 | 0.828 | 0.866 | 0.924 | 0.949 |
| `bm25_mt` | 0.399 | 0.550 | 0.609 | 0.665 | 0.725 | 0.765 |
| oracle over the five | **0.744** | 0.882 | 0.914 | 0.935 | 0.961 | 0.979 |

So fusion has about 0.15 of Recall@1 headroom at T3, and a reranker over `mE5`
is capped by its R@20 = 0.866. On T3b MIRACL the oracle is R@1 0.900 against
`me5` 0.797, and R@10 0.997 against 0.980, i.e. almost nothing left to gain.
Strict wins are reported with ties counted separately; 51% of T3 queries are
ties between the five systems (`results/analysis/x11_oracle_recall.csv`).

### Intervals resample the gold paragraph, not the question (X1.2, D43)

1,190 questions share 240 gold paragraphs. Resampling questions understates the
interval: the median T3 interval is **1.42× wider** under the cluster bootstrap
(max 1.88×), and T3b is unchanged (ratio 0.99) because its gold passages are
nearly unique, which is the correct behaviour.

| system | T3 `hi-en` Recall@1 | question-level 95% CI | **gold-paragraph 95% CI** |
| --- | ---: | --- | --- |
| `me5` | 0.597 | [0.568, 0.624] | **[0.547, 0.643]** |
| `bm25_mt` | 0.399 | [0.371, 0.426] | **[0.360, 0.440]** |
| `labse` | 0.231 | [0.204, 0.254] | **[0.191, 0.272]** |
| `muril` | 0.098 | [0.082, 0.114] | **[0.074, 0.124]** |

Every point estimate is unchanged; the cluster rows are logged under the
setting suffix `_cicluster` (`results/analysis/x12_cluster_ci.csv`).

### Length does not explain T3, and does not explain the cross-lingual penalty (X1.3)

Ranking all 10,240 candidates by paragraph length alone reaches R@1 = 0.0084
(longest first) and 0.0101 (shortest first) against a chance of 0.0001 and a
median gold rank of about 2,200. The D33 gold/distractor length mismatch
therefore speeds up the easy end of the task slightly but does not leak the
answer. The cross-lingual penalty (en–en minus hi–en) survives inside **every**
length bucket: `me5` 0.29–0.38, `labse` 0.18–0.32, `w2v` 0.15–0.41, `ft`
0.16–0.51. The curve is non-monotone and largest for the *shortest* gold
paragraphs (`me5` 0.602 in [25,75) versus 0.512 in [250,+); `labse` 0.496 versus
0.049), which points at long-paragraph pooling and truncation rather than a
monotone "long documents are harder" story
(`results/analysis/x13_*.csv`).

### Machine translation quality (X1.4)

opus-mt `hi→en` scores **chrF++ 47.90** on the XQuAD questions and **44.36** on
FLORES (median 46.4 / 43.6, p10 27.3 / 29.6). These are the baselines X2.1 must
beat. The 14.5% `bm25_mt` failure rate reproduces exactly (172 of 1,190), and
those failures do have worse translations (mean chrF++ 37.5 versus 49.4), but
they are not mostly mechanical: no untranslated Devanagari, no empty outputs,
no truncation, and 41 of 172 (24%) are attributable to a sense shift. The
remaining 128 need human reading and are left unlabelled rather than guessed
(`results/analysis/x14_t3_translations_labeled.csv`).

### `ft_ref` decomposition (X1.5)

| system | T1 `hi-en` P@1 | 95% CI |
| --- | ---: | --- |
| `ft` (ours, Procrustes) | 0.3299 | [0.3066, 0.3553] |
| unaligned released wiki + **our** Procrustes | 0.4540 | [0.4280, 0.4801] |
| `ft_ref` (released, RCSLS) | 0.4829 | [0.4588, 0.5076] |

Paired: data and training **+0.1241** [0.0967, 0.1509], 81% of the total
+0.1529; alignment method **−0.0288** [−0.0494, −0.0075] in `ft_ref`'s favour.
The gap is not a corpus-size effect and the report must say "data and training
setup". Leakage check: raw cosine top-1 is 0.373 on the MUSE train dictionary
and 0.545 on the held-out test dictionary, the opposite of leakage.

### Seed variance (X1.6) and the effect-size floor

| system | task | metric | seed 42 | seeds 43–45 mean | sd | spread |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `w2v` | T1 P@1 | 0.3759 | 0.3628 | 0.0024 | **0.004** |
| `ft` | T1 P@1 | 0.3361 | 0.3333 | 0.0036 | 0.006 |
| `w2v` | T3 R@1 | 0.2345 | 0.2199 | 0.0068 | 0.013 |
| `ft` | T3 R@1 | 0.2160 | 0.2199 | 0.0032 | 0.006 |

**Effect-size floor 0.018** (largest spread, `ft` T1 P@5). A tuned gain below
about 0.02 at T1 or 0.01 at T3 is not distinguishable from retraining noise.
The frozen seed-42 rows sit inside this noise, so they are a draw from the
distribution rather than a fixed reference.

### T3b contamination (X1.7, D46)

With the S28 8-token shingle rule, **81.0%** of the 20,734 T3b pool passages and
**90.6%** of the 734 judged-relevant ones share a shingle with the static
training text, against **24.0%** for a control of 2,000 held-out
`distractor`-shard paragraphs. The relevant rate is the one that bounds score
inflation. T3 itself is unaffected: its pool comes from the `distractor` shard,
which is disjoint from `train` by article id (D04).

## Second phase, Tier 2 interventions (2026-11-28)

All rows are `tuned` or `extended` and never modify a frozen row (D41). Detail
and reasoning in `docs/DECISIONS.md` under each X-item.

### The one large gain: a better translator (X2.1)

| model | FLORES dev | FLORES devtest | XQuAD |
| --- | ---: | ---: | ---: |
| opus-mt (frozen baseline) | 44.93 | 43.82 | 47.90 |
| **NLLB-200-distilled-600M** | **63.18** | **62.44** | **66.31** |

Selected on FLORES dev only (D42). On T3 `hi-en`, `bm25_mt` with NLLB reaches
Recall@1 **0.703** against 0.399 with opus: a purely lexical retriever now beats
`me5` (0.597). NLLB is CC-BY-NC-4.0, which is fine for this project but is
stated in the limitations.

### Translate-test closes most of the cross-lingual gap (X2.2)

| system | hi-en direct | **hi-en translate-test** | en-en ceiling | fraction of gap closed |
| --- | ---: | ---: | ---: | ---: |
| `w2v` | 0.234 | **0.446** | 0.499 | 80% |
| `ft` | 0.216 | **0.458** | 0.523 | 79% |
| `labse` | 0.231 | **0.440** | 0.485 | 83% |
| `me5` | 0.597 | **0.844** | 0.913 | 78% |

Every system recovers about 80% of its own en–en ceiling by moving the query
through MT, so the cross-lingual penalty is mostly a query-side problem. It also
collapses the static-versus-pretrained difference into a 0.018 band with only
`me5` separating.

### Chunking repairs LaBSE, not mE5 and not the static family (X2.5)

| system | whole paragraph | best chunked | note |
| --- | ---: | ---: | --- |
| `labse` | 0.231 | **0.404** | 1-sentence chunks, `max_len` 512 |
| `me5` | **0.597** | 0.551 | chunking hurts: it is already paragraph-trained |
| `w2v` | 0.234 | 0.244 | no meaningful gain |
| `ft` | 0.216 | 0.249 | no meaningful gain |

`max_len` 512 with whole paragraphs leaves LaBSE *exactly* unchanged (0.2311),
and it truncates only 3.1% of paragraphs, so the collapse is pooling, not
truncation.

### Fusion: real but small, and mostly BM25 (X2.4)

| system | best single component | z-score fusion | gain | oracle |
| --- | ---: | ---: | ---: | ---: |
| `me5` | 0.844 (translate-test) | **0.871** | +0.028 | 0.906 |
| `labse` | 0.703 (BM25) | **0.729** | +0.025 | 0.764 |
| `ft` | 0.703 (BM25) | **0.715** | +0.012 | 0.756 |
| `w2v` | 0.703 (BM25) | **0.720** | +0.017 | 0.755 |

95–96% of the oracle, but for `labse`, `ft` and `w2v` the best single component
*is* BM25, so the fusion is BM25 plus a little dense signal. It does not narrow
the family gap, because BM25 contributes equally to all four.

### Rejected: tuned BM25 (X2.3)

The 48-configuration cross-fit picked the lowest `b` everywhere and lifted
`en-en` Recall@1 from 0.835 to 0.853. It was rejected: within the shortest gold
paragraphs, where a length bonus cannot apply, the frozen `b=0.75` is better
(0.832 versus 0.761), and the whole gain sits in the longest bucket (0.634
versus 0.927). It is a length artefact of the D33 pool mismatch, not relevance.
`baselines.bm25` is unchanged and no `bm25-tuned` rows are logged.

## Analyses (S34 to S45)

Every analysis reads the frozen per-item files and the cached embeddings; none
retrains anything, so no frozen number can change. Outputs are in
`results/analysis/` and `results/plots/`; commands are in the README and
`scripts/run_all.sh`.

### H1 gap by granularity (S34, D50, D51)

Best static `w2v`, best pretrained `labse` (D07 rule on T2 MRR). Top-1 gaps with
paired 95% intervals:

| task | best pretrained | best static | gap | 95% CI |
| --- | --- | --- | ---: | --- |
| T1 | LaBSE | w2v | +0.134 | [+0.102, +0.165] |
| T2 | LaBSE | w2v | +0.107 | [+0.094, +0.120] |
| T3 | LaBSE | w2v | −0.003 | [−0.036, +0.026] |

The gap does not widen; the ordering is reversed, so **H1 is not supported**. The
full 2x2 grid (`gaps_grid.csv`) shows the T3 gap is −0.003 against LaBSE but
+0.362 against mE5, so the paragraph result depends heavily on which pretrained
model is chosen. Translate-test gaps are reported separately
(`gaps_translate_test.csv`) and are not pooled into the verdict.

### A2 frequency (S35, D54)

P@1 rises with frequency for every system; the very-frequent cross-validated band
is the closest static-versus-pretrained comparison (w2v .528 vs LaBSE .566, paired
+0.037 [0.018, 0.055]). The interval excludes zero, so **H2a is not supported**.
Source-side OOV is zero by construction; ~2.7% of gold translations fall outside
the shared English pool (`a2_oov_rates.csv`).

### A1 morphology (S36, D52, D53)

On the Stanza-defined inflected subset (n=225) fastText is +0.040 P@1 over w2v with
a paired interval [−0.018, 0.093], so **H2b is not supported**. Stanza labels are
indicative; a 30-word spot check is exported for a human.

### A4 vocabulary layers (S37, D55)

Etymology layers from Kaikki: Sanskritic 381, Perso-Arabic 91, English 64, other
loan 4, unknown 918 (63%, reported not guessed). The static-versus-pretrained
ordering is stable across layers.

### A5 entity density (S38)

Entity density does not hurt T2: the encoders are at ceiling in every bin and the
static systems are slightly better on entity-dense sentences.

### A6 word shuffling (S39, D56)

Shuffle effect = shuffled − re-joined, averaged over 5 seeds (1 for `bm25_mt`,
which re-translates each shuffle).

| task | system | shuffle effect | 95% CI |
| --- | --- | ---: | --- |
| T2 | w2v / ft / ft_ref | 0.000 | [0, 0] |
| T2 | LaBSE | −0.0005 | [−0.0015, 0.0000] |
| T2 | mE5 | −0.0044 | [−0.0068, −0.0022] |
| T2 | MuRIL | −0.3463 | [−0.3662, −0.3268] |
| T2 | bm25_mt (MT, separate) | −0.1603 | [−0.1772, −0.1439] |
| T3 | w2v / ft / ft_ref | 0.000 | [0, 0] |
| T3 | LaBSE | −0.0018 | [−0.0173, 0.0145] |
| T3 | mE5 | −0.1289 | [−0.1486, −0.1097] |
| T3 | MuRIL | −0.0647 | [−0.0792, −0.0519] |

Bag-of-words drop is exactly zero (asserted). The pretrained drop depends on the
encoder and the granularity, so **H3 is supported** with that qualification.

### A3 polysemy probe (S40, D57)

Human-owned; validated and scored only on `verified` rows. At submission the probe
has no verified rows, so it reports the pipeline and validation rules, not a
result.

### Failure taxonomy (S43, S45)

`analysis/s43_failure_sample.py` exports 50 T2 and 25 T3 top-1 failures for the
best static system (LaBSE has zero T2 failures, a real ceiling result) plus 25 T3
failures for LaBSE, with empty label columns and a 20-item overlap file for
Cohen's kappa. The two systems' T3 failure sets overlap on only 1 of ~49 items,
which is itself informative. Labels are human work; `a8_taxonomy.py` aggregates
them and reports unlabelled rows rather than guessing. At submission no row is
labelled, so it lists the files and stops.


### A3 polysemy probe (AI-verified, D61)

The 40 probe rows (कल, आम, सोना, बाल, कर; 4 per sense) were verified by an AI
annotator at the humans' request, not by a native speaker, so the numbers below are
an AI verification of the probe, not a human one. Scored qualitatively, no CIs:

| system | n | passed | pass rate | mean margin |
|---|---:|---:|---:|---:|
| LaBSE | 40 | 40 | 1.000 | .438 |
| MuRIL | 40 | 40 | 1.000 | .003 |
| mE5 | 40 | 39 | .975 | .093 |
| ft_ref | 40 | 38 | .950 | .230 |
| ft | 40 | 37 | .925 | .244 |
| w2v | 40 | 34 | .850 | .220 |

MuRIL's 1.000 is not discrimination: its margins are near-constant (.003), so it
sits just above the decision boundary for every item. The informative contrast is
LaBSE (.438) versus the static systems (.22 to .24): the contextual encoder uses
the sentence, the averaging systems only the context words, which is the designed
difference. `results/analysis/polysemy.csv`, `polysemy_summary.csv`.

### Failure taxonomy (AI-labelled, D60)

All 219 taxonomy rows are labelled (AI, codebook-checked) and aggregated by
`analysis/a8_taxonomy.py`. The overlap set has two independent AI passes; Cohen's
kappa is **0.444** on n=20, which is AI-vs-AI reproducibility, **not** human
inter-annotator agreement. Category counts over the 100 sampled failures:

| category | T2 w2v | T3 w2v | T3 LaBSE |
|---|---:|---:|---:|
| distractor near-duplicate / topical confusion | 25 | 15 | 16 |
| named entity or transliteration | 16 | 10 | 9 |
| polysemy / sense ambiguity | 4 | 0 | 0 |
| numbers, dates or units | 3 | 0 | 0 |
| short or low-content sentence | 1 | 0 | 0 |
| translation divergence | 1 | 0 | 0 |

T3 failures are dominated by topical confusion, which follows from the pool design
(240 gold + 10,000 topically adjacent distractors, D33); named entities are the
second category in every setting. The polysemy and number categories appear only at
the sentence level. `results/analysis/taxonomy_counts.csv`,
`taxonomy_exemplars.csv`, `taxonomy_kappa.csv`, `results/plots/taxonomy_distribution.*`.
