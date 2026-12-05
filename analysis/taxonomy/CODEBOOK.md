# Failure taxonomy codebook (S44)

Fixed before labelling and recorded from PLAN S44. Do not invent or rename
categories mid-stream; use category 12 (`other`) with a free-text `notes` entry
for anything that does not fit, and record any codebook change in
`docs/DECISIONS.md`.

Assign **one primary** category per failure and, optionally, a **secondary**
category. The failure is a T2 or T3 **top-1 miss**: the system did not rank the
gold item first. Judge the reason for that miss from the Hindi query, the gold
English text and the retrieved English text in the row.

| id | category | use when |
|---|---|---|
| 1 | inflection/morphology | the query word or a key term appears in a different inflected form than the gold translation expects (case, number, gender, verb form), so surface matching fails. |
| 2 | polysemy/sense ambiguity | a word in the query has several senses and the system matched the wrong one, or the gold translation reflects a different sense than the retrieved one. |
| 3 | named entity or transliteration | a proper noun, acronym or transliterated name is mangled or unmatched between Hindi and English forms (e.g. a person, place, organisation, product). |
| 4 | vocabulary layer mismatch | the miss turns on an etymological stratum (Sanskritic vs Perso-Arabic vs English loan) that the representation handles poorly. Cite A4. |
| 5 | multiword expression, light verb or idiom | the relevant unit is a multiword expression, light-verb construction or idiom whose meaning is not compositional. |
| 6 | numbers, dates or units | the distinguishing content is a number, date, time or unit that the system confused or dropped. |
| 7 | word order or syntactic divergence | the Hindi and English structures differ in order (e.g. verb-final vs verb-medial) in a way that changed the match. |
| 8 | short or low-content sentence | the sentence carries too little lexical content for a fair match (very short, mostly function words). |
| 9 | translation divergence | the gold is a free paraphrase rather than a close translation, so the system is penalised for a legitimate difference, not an error. |
| 10 | distractor near-duplicate or topical confusion | T3 only: a distractor paragraph is topically close or near-duplicate and overtakes the gold. |
| 11 | truncation | T3 only: a long Hindi paragraph was cut by the encoder's length limit and lost the evidence. Cite the truncation figures. |
| 12 | other | none of the above; explain in `notes`. |

## Agreement protocol

1. Both annotators label the **overlap** items independently first
   (`overlap_labels.csv`, one block of rows per annotator). Do not discuss
   individual items until both blocks are filled.
2. Compute Cohen's kappa on the overlap primary labels with
   `uv run python analysis/a8_taxonomy.py`. Report the value honestly, even if
   low; if it is below about 0.4, revise the codebook wording before continuing.
3. Split the remaining worklist rows between the two annotators (the split is a
   human decision), fill `annotator` on every row, then re-run the aggregation.

## File layout

- `analysis/taxonomy/failures_<system>__<task>.csv` — the raw sampled failures
  (S43), one row per failure. Generated, do not edit.
- `analysis/taxonomy/labelling_worklist.csv` — the unique failures **not** in the
  overlap set, for splitting between annotators. Empty label columns.
- `analysis/taxonomy/overlap_labels.csv` — the overlap items in long format:
  two rows per item, one per annotator, for independent labelling and kappa.
- After labelling, `analysis/a8_taxonomy.py` reads the labelled files and writes
  `results/analysis/taxonomy_kappa.csv`, `taxonomy_counts.csv`,
  `taxonomy_exemplars.csv` and `results/plots/taxonomy_distribution.*`.

Use `uv run python analysis/taxonomy/validate_labels.py` before aggregating; it
rejects a category name that is not one of the twelve and reports completeness.
