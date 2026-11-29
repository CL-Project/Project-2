"""Tests for the X2.1 multi-model translation support.

Three things can silently produce wrong translations and are pinned here:

1. **A shared cache.** Cache files record no model id, so a new model reading
   ``xquad_hi2en.tsv`` would serve opus translations under its own name.
2. **A missing forced decoder start.** NLLB and IndicTrans2 translate into the
   wrong language (or the source language) without it and never raise.
3. **A wrong model being reused.** The module-level translator is kept when the
   settings dict matches, and two NLLB sizes share every flag except the id.
"""

import pytest

from src import mt


class _RecordingTranslator:
    """Deterministic stand-in that records which settings it was built with."""

    instances: list["_RecordingTranslator"] = []

    def __init__(self, settings):
        self.settings = settings
        self.seen: list[str] = []
        _RecordingTranslator.instances.append(self)

    def translate(self, texts, batch_size):
        self.seen.extend(texts)
        return [f"[{self.settings['name']}] {text}" for text in texts]

    def free(self):
        return None


@pytest.fixture()
def recording(monkeypatch):
    _RecordingTranslator.instances = []
    monkeypatch.setattr(mt, "_Translator", _RecordingTranslator)
    monkeypatch.setattr(mt, "_TRANSLATOR", None)
    yield _RecordingTranslator.instances
    monkeypatch.setattr(mt, "_TRANSLATOR", None)


# --- settings resolution -----------------------------------------------------


def test_default_settings_are_the_frozen_baseline():
    settings = mt.resolve_settings()
    assert settings["name"] == "opus"
    assert settings["family"] == "opus"
    assert settings["hf_id"] == "Helsinki-NLP/opus-mt-hi-en"


def test_explicit_opus_matches_the_default():
    assert mt.resolve_settings("opus") == mt.resolve_settings()


def test_every_alternative_is_selectable():
    names = mt.available_models()
    assert names[0] == "opus"
    for name in names[1:]:
        settings = mt.resolve_settings(name)
        assert settings["name"] == name
        assert settings["family"] in mt.FAMILIES


def test_unknown_model_fails_instead_of_falling_back():
    with pytest.raises(KeyError, match="unknown MT model"):
        mt.resolve_settings("does-not-exist")


def test_two_nllb_sizes_do_not_share_settings():
    """The translator is reused when settings match; sizes must differ."""
    small = mt.resolve_settings("nllb600m")
    large = mt.resolve_settings("nllb1b3")
    assert small != large
    assert small["hf_id"] != large["hf_id"]


def test_defaults_are_filled_so_comparisons_are_meaningful():
    settings = mt.resolve_settings("nllb600m")
    for key in ("src_lang", "tgt_lang", "num_beams", "max_length", "batch_size"):
        assert key in settings


def test_unknown_family_is_rejected():
    config = mt.load_config()
    config["baselines"]["mt_alternatives"]["broken"] = {"hf_id": "x/y", "family": "wat"}
    with pytest.raises(ValueError, match="unknown MT family"):
        mt.resolve_settings("broken", config)


# --- per-model cache files ---------------------------------------------------


def test_baseline_keeps_the_original_cache_name():
    assert mt.variant_cache_path("data/xquad_hi2en.tsv", None).name == "xquad_hi2en.tsv"
    assert mt.variant_cache_path("data/xquad_hi2en.tsv", "opus").name == "xquad_hi2en.tsv"


def test_alternative_gets_its_own_cache_name():
    path = mt.variant_cache_path("data/processed/xquad_hi2en.tsv", "nllb600m")
    assert path.name == "xquad_hi2en.nllb600m.tsv"
    assert path.parent.name == "processed"


def test_each_model_gets_a_distinct_cache_file():
    base = "data/xquad_hi2en.tsv"
    names = {mt.variant_cache_path(base, name).name for name in mt.available_models()}
    assert len(names) == len(mt.available_models())


def test_alternative_model_cannot_read_the_baseline_cache(tmp_path, recording):
    """The guard that makes the whole per-model cache scheme safe."""
    with pytest.raises(ValueError, match="refusing to use the baseline translation cache"):
        mt.translate_cached(["वाक्य"], tmp_path / "xquad_hi2en.tsv", model="nllb600m")
    with pytest.raises(ValueError, match="refusing to use the baseline translation cache"):
        mt.translate_cached(["वाक्य"], tmp_path / "flores_hi2en.tsv", model="nllb600m")


def test_alternative_model_writes_its_own_cache(tmp_path, recording):
    cache = tmp_path / "xquad_hi2en.nllb600m.tsv"
    out = mt.translate_cached(["वाक्य"], cache, model="nllb600m")
    assert out == ["[nllb600m] वाक्य"]
    assert cache.exists()


def test_switching_models_rebuilds_the_translator(tmp_path, recording):
    mt.translate_cached(["एक"], tmp_path / "xquad_hi2en.nllb600m.tsv", model="nllb600m")
    mt.translate_cached(["दो"], tmp_path / "xquad_hi2en.nllb1b3.tsv", model="nllb1b3")
    assert len(recording) == 2, "two different models must not share one translator"
    assert recording[0].settings["name"] != recording[1].settings["name"]


def test_same_model_reuses_the_translator(tmp_path, recording):
    cache = tmp_path / "xquad_hi2en.nllb600m.tsv"
    mt.translate_cached(["एक"], cache, model="nllb600m")
    mt.translate_cached(["दो"], cache, model="nllb600m")
    assert len(recording) == 1


def test_baseline_still_uses_its_own_cache_untouched(tmp_path, recording):
    cache = tmp_path / "xquad_hi2en.tsv"
    assert mt.translate_cached(["वाक्य"], cache) == ["[opus] वाक्य"]


# --- forced decoder start ----------------------------------------------------


class _FakeTokenizer:
    def __init__(self, mapping, unk_id=0):
        self._mapping = mapping
        self.unk_token_id = unk_id

    def convert_tokens_to_ids(self, token):
        return self._mapping.get(token, self.unk_token_id)


def test_opus_needs_no_forced_start():
    translator = mt._Translator(mt.resolve_settings("opus"))
    translator._tokenizer = _FakeTokenizer({})
    assert translator._forced_start() is None


def test_nllb_forces_the_english_token():
    translator = mt._Translator(mt.resolve_settings("nllb600m"))
    translator._tokenizer = _FakeTokenizer({"eng_Latn": 256047})
    assert translator._forced_start() == 256047


def test_missing_target_token_refuses_to_generate():
    """Silently generating without the token translates into the wrong language."""
    translator = mt._Translator(mt.resolve_settings("nllb600m"))
    translator._tokenizer = _FakeTokenizer({})
    with pytest.raises(RuntimeError, match="not in the vocabulary"):
        translator._forced_start()
