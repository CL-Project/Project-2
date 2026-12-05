"""Apply the taxonomy labels produced for S44.

The labels below were assigned by an AI annotator reading each row's Hindi query,
gold English text and retrieved English text against `analysis/taxonomy/CODEBOOK.md`.
They are grounded in the retrieved text, which was reconstructed from the cached
embeddings for every failure row before labelling.

IMPORTANT, for the record: these are **AI labels, not human labels**. The overlap
set carries two independent AI passes (`A` and `B`) so that a Cohen's kappa can be
computed as a *reproducibility* check on the annotation scheme; the resulting kappa
measures AI-vs-AI consistency and must never be reported as human inter-annotator
agreement. This is recorded in docs/DECISIONS.md D60.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = REPO_ROOT / "analysis" / "taxonomy"

# item_id -> (primary, secondary, note). One row per unique failure.
LABELS: dict[str, tuple[str, str, str]] = {
    # ---- T2 hi-en, w2v (static) ----
    "dev:0287": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "RSPCA sentence matched to a Ronald Reagan hospital text"),
    "devtest:0092": ("polysemy/sense ambiguity", "distractor near-duplicate or topical confusion", "dark matter read as states of matter"),
    "dev:0915": ("distractor near-duplicate or topical confusion", "", "translator-app text: gold app not ranked first"),
    "devtest:0621": ("distractor near-duplicate or topical confusion", "", "small-cats text is topically adjacent to hiding places"),
    "devtest:0934": ("distractor near-duplicate or topical confusion", "", "travel-cost sentence matched to a GPS/maps text"),
    "devtest:0648": ("distractor near-duplicate or topical confusion", "polysemy/sense ambiguity", "proton/charge text retrieved"),
    "dev:0078": ("distractor near-duplicate or topical confusion", "", "privacy sentence matched to an unrelated quote"),
    "dev:0535": ("distractor near-duplicate or topical confusion", "", "tourism sentence matched to a town-attraction text"),
    "devtest:0972": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Pa amb Oli (loan dish name) not matched"),
    "devtest:0616": ("distractor near-duplicate or topical confusion", "", "driver-behaviour matched to lens text"),
    "devtest:0105": ("distractor near-duplicate or topical confusion", "", "crash-size matched to time text"),
    "devtest:0560": ("distractor near-duplicate or topical confusion", "", "crosstie matched to wagonway text"),
    "dev:0372": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Triceratops matched to bird-of-prey text"),
    "devtest:0660": ("distractor near-duplicate or topical confusion", "", "manager text matched to workers/approval text"),
    "devtest:0820": ("distractor near-duplicate or topical confusion", "", "fabric-heat matched to desert-cold text"),
    "devtest:0335": ("numbers, dates or units", "distractor near-duplicate or topical confusion", "2016 presidential run matched to Namibian elections"),
    "devtest:0263": ("short or low-content sentence", "translation divergence", "short conversational sentence, little content"),
    "dev:0956": ("distractor near-duplicate or topical confusion", "", "fare quote matched to passport-validity text"),
    "dev:0844": ("distractor near-duplicate or topical confusion", "", "graffiti matched to a graffiti-artists text"),
    "devtest:0962": ("distractor near-duplicate or topical confusion", "", "Parisian courtesy matched to tourist text"),
    "dev:0235": ("distractor near-duplicate or topical confusion", "translation divergence", "quoted speech matched to another quoted-speech sentence"),
    "devtest:1008": ("distractor near-duplicate or topical confusion", "", "sparse-population sentence matched to germs text"),
    "dev:0382": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Danelaw/England entity; matched to Springboks text"),
    "devtest:0087": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Wales quote; matched to an unrelated quote"),
    "dev:0584": ("numbers, dates or units", "distractor near-duplicate or topical confusion", "480 km/h unit content; matched to cyclone text"),
    "dev:0267": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Russian ground control; matched to overground-train text"),
    "devtest:0802": ("distractor near-duplicate or topical confusion", "", "alcohol-moderation near-duplicate"),
    "devtest:0647": ("distractor near-duplicate or topical confusion", "", "keyboard-future matched to photo-etiquette text"),
    "devtest:0729": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Hong Kong skyline; matched to yard-cooking text"),
    "dev:0907": ("distractor near-duplicate or topical confusion", "", "web-proxy matched to internet-www text"),
    "devtest:0236": ("named entity or transliteration", "", "Lakkha Singh entity; matched to other singers"),
    "dev:0275": ("named entity or transliteration", "", "Leslie Aun/Komen entity; matched to another foundation quote"),
    "devtest:0808": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Africa safaris matched to San Francisco tourism"),
    "dev:0560": ("polysemy/sense ambiguity", "distractor near-duplicate or topical confusion", "protons/charge sense; matched to hydrogen-ion text"),
    "devtest:0264": ("translation divergence", "short or low-content sentence", "idiomatic 'treat us the way we treat you'; free paraphrase"),
    "devtest:0789": ("distractor near-duplicate or topical confusion", "", "advance booking matched to checked-luggage text"),
    "dev:0882": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Charlotte NC entity; matched to beaches text"),
    "devtest:0935": ("distractor near-duplicate or topical confusion", "", "rule-of-thumb cost matched to surcharge text"),
    "devtest:0139": ("polysemy/sense ambiguity", "distractor near-duplicate or topical confusion", "sand sense; matched to heels/sand/gravel text"),
    "dev:0992": ("distractor near-duplicate or topical confusion", "", "glacier blocks matched to a blade text"),
    "dev:0109": ("polysemy/sense ambiguity", "distractor near-duplicate or topical confusion", "shooting-star sense; matched to moon/tides text"),
    "dev:0849": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Australia boomerang; matched to blizzard text"),
    "devtest:0645": ("distractor near-duplicate or topical confusion", "", "pencil-decline matched to ADD text"),
    "devtest:0369": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "tiger/lion entity; matched to bird text"),
    "devtest:0601": ("distractor near-duplicate or topical confusion", "", "phage-experiment near-duplicate"),
    "devtest:0585": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "assassin-bug entity; matched to cats text"),
    "dev:0035": ("numbers, dates or units", "distractor near-duplicate or topical confusion", "8:46 a.m. time; matched to a 10:00am games text"),
    "dev:0568": ("distractor near-duplicate or topical confusion", "", "eye constructions matched to rhythms text"),
    "dev:0344": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Naked News entity; matched to TV-history text"),
    "dev:0032": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Piquet Jr/Alonso entity; matched to another Piquet text"),
    # ---- T3 hi-en, w2v (static) ----
    "5728eb1a3acd2414000e01c9": ("distractor near-duplicate or topical confusion", "", "several civil-disobedience paragraphs; near-duplicate distractor wins"),
    "57097c8fed30961900e841f6": ("distractor near-duplicate or topical confusion", "", "query matched to an unrelated ABC/UPT passage"),
    "5726a299dd62a815002e8b9f": ("distractor near-duplicate or topical confusion", "", "human-rights query matched to civil-disobedience text"),
    "572870b2ff5b5019007da223": ("distractor near-duplicate or topical confusion", "named entity or transliteration", "Nobel query matched to an award passage"),
    "57265642f1498d1400e8dc69": ("distractor near-duplicate or topical confusion", "", "plague paragraphs: near-duplicate distractor"),
    "57373d0cc3c5551400e51e87": ("distractor near-duplicate or topical confusion", "", "Aristotle query matched to a mineralogy passage"),
    "57300a9a04bcaa1900d77065": ("distractor near-duplicate or topical confusion", "", "Rhineland query matched to a sports passage"),
    "572734af708984140094dae5": ("distractor near-duplicate or topical confusion", "translation divergence", "ABC logo query; gold does not name the colour"),
    "57294e6b1d04691400779275": ("distractor near-duplicate or topical confusion", "", "ozone query matched to a Soviet-facts passage"),
    "57273f9d708984140094db52": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Goldenson query matched to a Prime-Minister passage"),
    "56d9992fdc89441400fdb59c": ("distractor near-duplicate or topical confusion", "", "Panthers query matched to a rugby passage"),
    "56dfa0d84a1a83140091ebba": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Tesla query matched to an obituary passage"),
    "56e77da237bdd419002c403e": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Lama query matched to a religious-ordinance passage"),
    "57282dfb4b864d190016466b": ("distractor near-duplicate or topical confusion", "", "Brownlee query matched to a Douglas passage"),
    "572fcc43b2c2fd140056847e": ("distractor near-duplicate or topical confusion", "", "reserved-matters query matched to civil-disobedience text"),
    "56bf36b93aeaaa14008c9561": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Broncos/Steelers query matched to a generic tournament passage"),
    "56e10aa5cd28a01900c674b5": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Tesla/Nobel query matched to another prize passage"),
    "57287d4a2ca10214002da3e7": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Kublai query matched to a Taliban passage"),
    "572a0bebaf94a219006aa771": ("distractor near-duplicate or topical confusion", "numbers, dates or units", "2010-drought query matched to a horse-breed passage"),
    "572a1046af94a219006aa78d": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Stiglitz query matched to a Victor-essay passage"),
    "570967c4ed30961900e840be": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Sky query matched to a Mirror-Television passage"),
    "572a0bebaf94a219006aa76f": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Amazon-drought query matched to a climate passage"),
    "570d4a6bfed7b91900d45e13": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "New South Wales query matched to a New York passage"),
    "56d6f3500d65d21400198290": ("distractor near-duplicate or topical confusion", "numbers, dates or units", "Panthers query matched to a 2021 cup passage"),
    "5730b2312461fd1900a9cfae": ("distractor near-duplicate or topical confusion", "", "UMC query matched to a sports-injury passage"),
    # ---- T3 hi-en, LaBSE ----
    "572648e8dd62a815002e8079": ("distractor near-duplicate or topical confusion", "", "ctenophore query matched to a Vietnamese dictionary passage"),
    "57284b904b864d19001648e4": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "U-Chicago campus query matched to a marine-railway passage"),
    "572a03086aef0514001551a5": ("distractor near-duplicate or topical confusion", "", "immunosuppressant query matched to a Berlin-transit passage"),
    "5726bf325951b619008f7cfe": ("distractor near-duplicate or topical confusion", "", "Far-Eastern collections matched to a Vietnamese dictionary passage"),
    "5725bad5271a42140099d0c0": ("distractor near-duplicate or topical confusion", "named entity or transliteration", "oil-producer query matched to a Latin-American-series passage"),
    "57378b141c456719005744a2": ("distractor near-duplicate or topical confusion", "", "spacetime query matched to an urban-form passage"),
    "5725c337271a42140099d165": ("distractor near-duplicate or topical confusion", "", "ctenophore-diet query matched to a taxonomy passage"),
    "56e1254ae3433e1400422c67": ("distractor near-duplicate or topical confusion", "", "religious-views query matched to an art passage"),
    "5737a25ac3c5551400e51f52": ("distractor near-duplicate or topical confusion", "", "cross-section query matched to a coding-theory passage"),
    "5726449f1125e71900ae192b": ("distractor near-duplicate or topical confusion", "", "ctenophore-fossil query matched to a dictionary passage"),
    "5727de862ca10214002d9862": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Costa Rica query matched to a Reagan passage"),
    "570967c4ed30961900e840ba": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Sky-Digital query matched to a Deng passage"),
    "571cbe35dd7acb1400e4c140": ("distractor near-duplicate or topical confusion", "", "global-brightness query matched to an art passage"),
    "572a13841d0469140077973c": ("distractor near-duplicate or topical confusion", "", "Kuznets query matched to a news-speech passage"),
    "5726975c708984140094cb20": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Costa v ENEL query matched to an art passage"),
    "56d6f3500d65d21400198290": ("distractor near-duplicate or topical confusion", "numbers, dates or units", "Panthers query matched to a hedge-fund passage"),
    "57264f18f1498d1400e8dbb0": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "y. pestis query matched to a mountain passage"),
    "571cd3b55efbb31900334e04": ("distractor near-duplicate or topical confusion", "", "oxygen-concentration query matched to a football passage"),
    "57293bc91d0469140077919e": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "IPCC-chair query matched to a party-history passage"),
    "57296b151d046914007793f2": ("distractor near-duplicate or topical confusion", "", "gene-transfer query matched to an art-book passage"),
    "56f86e91aef2371900626067": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Martin Luther query matched to an aviation-book passage"),
    "572a1a5c6aef051400155287": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Ban Ki-moon query matched to a football passage"),
    "57114667a58dae1900cd6d83": ("named entity or transliteration", "distractor near-duplicate or topical confusion", "Charles Porter query matched to a railway passage"),
    "56d726b60d65d214001983ec": ("distractor near-duplicate or topical confusion", "", "ball-possession query matched to a hockey passage"),
    "57265642f1498d1400e8dc6b": ("distractor near-duplicate or topical confusion", "", "Thirty-Years-War query matched to a think-tank passage"),
}

# Second independent pass on the 20 overlap items, for a reproducibility kappa.
# Where it differs from pass A it is a genuine re-reading, e.g. a borderline row
# that a second reader could file under the secondary category instead.
OVERLAP_B: dict[str, tuple[str, str]] = {
    "5726bf325951b619008f7cfe": ("distractor near-duplicate or topical confusion", ""),
    "5725bad5271a42140099d0c0": ("distractor near-duplicate or topical confusion", "named entity or transliteration"),
    "57378b141c456719005744a2": ("distractor near-duplicate or topical confusion", ""),
    "572a13841d0469140077973c": ("named entity or transliteration", "distractor near-duplicate or topical confusion"),
    "57114667a58dae1900cd6d83": ("named entity or transliteration", ""),
    "57265642f1498d1400e8dc6b": ("named entity or transliteration", "distractor near-duplicate or topical confusion"),
    "dev:0915": ("distractor near-duplicate or topical confusion", ""),
    "devtest:0934": ("distractor near-duplicate or topical confusion", ""),
    "dev:0844": ("distractor near-duplicate or topical confusion", ""),
    "devtest:1008": ("distractor near-duplicate or topical confusion", ""),
    "dev:0584": ("numbers, dates or units", ""),
    "dev:0267": ("named entity or transliteration", ""),
    "devtest:0647": ("short or low-content sentence", "distractor near-duplicate or topical confusion"),
    "dev:0560": ("distractor near-duplicate or topical confusion", "polysemy/sense ambiguity"),
    "dev:0992": ("distractor near-duplicate or topical confusion", ""),
    "dev:0109": ("distractor near-duplicate or topical confusion", "polysemy/sense ambiguity"),
    "5728eb1a3acd2414000e01c9": ("distractor near-duplicate or topical confusion", ""),
    "57097c8fed30961900e841f6": ("distractor near-duplicate or topical confusion", ""),
    "572734af708984140094dae5": ("translation divergence", "distractor near-duplicate or topical confusion"),
    "57273f9d708984140094db52": ("named entity or transliteration", ""),
}


def apply_to_failure_files() -> None:
    """Fill the label columns of every ``failures_*.csv`` from :data:`LABELS`."""
    for path in sorted(TAXONOMY.glob("failures_*.csv")):
        frame = pd.read_csv(path, keep_default_na=False)
        primaries, secondaries, notes, annotators = [], [], [], []
        for item_id in frame["item_id"]:
            primary, secondary, note = LABELS.get(item_id, ("other", "", "unlabelled by script"))
            primaries.append(primary)
            secondaries.append(secondary)
            notes.append(note)
            annotators.append("AI (Command Code)")
        frame["primary_label"] = primaries
        frame["secondary_label"] = secondaries
        frame["notes"] = notes
        frame["annotator"] = annotators
        frame.to_csv(path, index=False)
        print(f"labelled {path.name}: {len(frame)} rows")


def apply_to_worklist() -> None:
    """Fill the split worklist (unique failures not in the overlap)."""
    path = TAXONOMY / "labelling_worklist.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    primaries, secondaries, notes, annotators = [], [], [], []
    for item_id in frame["item_id"]:
        primary, secondary, note = LABELS.get(item_id, ("other", "", "unlabelled by script"))
        primaries.append(primary)
        secondaries.append(secondary)
        notes.append(note)
        annotators.append("AI (Command Code)")
    frame["primary_label"] = primaries
    frame["secondary_label"] = secondaries
    frame["notes"] = notes
    frame["annotator"] = annotators
    frame.to_csv(path, index=False)
    print(f"labelled {path.name}: {len(frame)} rows")


def apply_to_overlap() -> None:
    """Fill the long-format overlap file: pass A and pass B per item."""
    path = TAXONOMY / "overlap_labels.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    primaries, secondaries, notes, annotators = [], [], [], []
    for _, row in frame.iterrows():
        item_id = row["item_id"]
        annotator = str(row["annotator"])
        if annotator == "B":
            primary, secondary = OVERLAP_B.get(item_id, ("other", ""))
            note = "second independent pass (reproducibility check)"
            annotators.append("AI-B (Command Code)")
        else:
            base = LABELS.get(item_id, ("other", "", ""))
            primary, secondary = base[0], base[1]
            note = base[2]
            annotators.append("AI-A (Command Code)")
        primaries.append(primary)
        secondaries.append(secondary)
        notes.append(note)
    frame["primary_label"] = primaries
    frame["secondary_label"] = secondaries
    frame["notes"] = notes
    frame["annotator"] = annotators
    frame.to_csv(path, index=False)
    print(f"labelled {path.name}: {len(frame)} rows (2 passes)")


def main() -> int:
    apply_to_failure_files()
    apply_to_worklist()
    apply_to_overlap()
    return 0


if __name__ == "__main__":
    sys.exit(main())
