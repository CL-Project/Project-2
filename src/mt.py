"""Machine translation for the ``bm25_mt`` baseline (S17, S29) and X2.1.

Helsinki-NLP/opus-mt-hi-en translates Hindi queries to English so that English
BM25 can be used as a cross-lingual baseline.  Translations are cached to a TSV
so a re-run never re-generates them, and the cache is keyed by the exact input
text: a mismatch (different sentence list) fails instead of silently pairing the
wrong translation with a query.

Second phase (X2.1) adds better translators behind the same interface.  Three
model families are supported, because they do not share an input format:

* ``opus`` — Marian.  Plain ``max_length`` generation.
* ``nllb`` — NLLB-200.  The tokenizer needs ``src_lang`` and generation needs a
  forced ``eng_Latn`` start token, or the model translates into the wrong
  language (or into the source language) without raising.
* ``indictrans`` — IndicTrans2.  Needs ``trust_remote_code`` and its own
  pre/post-processing helper, and works on a list of sentences at a time.

Only opus is available without extra downloads; the alternatives are declared in
``configs/models.yaml`` under ``baselines.mt_alternatives``.

**Every model gets its own cache file.**  The cache holds no model id, so
pointing a new model at ``xquad_hi2en.tsv`` would silently serve opus
translations under the new model's name; :func:`translate_cached` refuses that.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_CONFIG_PATH = REPO_ROOT / "configs" / "models.yaml"

LOGGER = logging.getLogger("mt")

_CACHE_HEADER = ("source", "translation")

FAMILIES = ("opus", "nllb", "indictrans")

DEFAULT_SETTINGS: dict[str, Any] = {
    "family": "opus",
    "fp16": True,
    "num_beams": 4,
    "max_length": 256,
    "batch_size": 32,
    "src_lang": "hin_Deva",
    "tgt_lang": "eng_Latn",
}

# The frozen baseline's cache.  A named model must never read or write it.
DEFAULT_CACHE_NAMES = ("xquad_hi2en.tsv", "flores_hi2en.tsv")


def load_config(path: Path = MODELS_CONFIG_PATH) -> dict[str, Any]:
    """Load ``configs/models.yaml``."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def available_models(config: dict[str, Any] | None = None) -> list[str]:
    """Return the selectable MT model names (``opus`` first)."""
    models = load_config() if config is None else config
    alternatives = models["baselines"].get("mt_alternatives", {}) or {}
    return ["opus", *sorted(alternatives)]


def resolve_settings(
    model: str | None = None, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the **effective** settings for an MT model.

    Defaults are filled in here rather than at use sites, so two settings dicts
    compare equal only when they really describe the same model.  The model name
    is part of the dict for the same reason: the module-level translator is
    reused when the settings match, and two NLLB sizes share every other flag.

    Args:
        model: ``None`` or ``"opus"`` for the frozen baseline, otherwise a key of
            ``baselines.mt_alternatives``.
        config: pre-loaded ``configs/models.yaml``.

    Raises:
        KeyError: for an unknown model name, so a typo fails instead of silently
            falling back to opus.
    """
    models = load_config() if config is None else config
    baselines = models["baselines"]
    alternatives = baselines.get("mt_alternatives", {}) or {}

    if model in (None, "opus"):
        block = dict(baselines["mt"])
        name = "opus"
    else:
        if model not in alternatives:
            raise KeyError(f"unknown MT model {model!r}; available: {available_models(models)}")
        block = dict(alternatives[model])
        name = model

    settings = dict(DEFAULT_SETTINGS)
    settings.update(block)
    family = settings.get("family", "opus")
    if family not in FAMILIES:
        raise ValueError(f"unknown MT family {family!r} for {name!r}; expected one of {FAMILIES}")
    settings["family"] = family
    settings["name"] = name
    return settings


def variant_cache_path(default_path: Path | str, model: str | None) -> Path:
    """Return the cache file for ``model``, derived from the baseline's name.

    ``xquad_hi2en.tsv`` becomes ``xquad_hi2en.nllb600m.tsv``; the baseline name
    keeps its original file so the frozen rows stay reproducible.
    """
    path = Path(default_path)
    if model in (None, "opus"):
        return path
    return path.with_name(f"{path.stem}.{model}{path.suffix}")


def _read_cache(path: Path) -> dict[str, str]:
    """Read a two-column TSV cache, returning ``{}`` when it does not exist."""
    if not path.exists():
        return {}
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if tuple(header) != _CACHE_HEADER:
            raise RuntimeError(f"{path} has an unexpected header: {header!r}")
        for line in handle:
            source, _, translation = line.rstrip("\n").partition("\t")
            mapping[source] = translation
    return mapping


def _write_cache(path: Path, mapping: dict[str, str]) -> None:
    """Write the translation cache atomically, preserving insertion order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tsv.part")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(_CACHE_HEADER) + "\n")
        for source, translation in mapping.items():
            handle.write(f"{source}\t{translation}\n")
    temporary.replace(path)


class _Translator:
    """Lazily loaded translation model (opus, NLLB or IndicTrans2)."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self._tokenizer: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._device = "cuda" if self._cuda() else "cpu"

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return False
        return torch.cuda.is_available()

    @property
    def family(self) -> str:
        """Return the model family this translator drives."""
        return str(self.settings.get("family", "opus"))

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        hf_id = self.settings["hf_id"]
        half = bool(self.settings.get("fp16", False)) and self._device == "cuda"
        dtype = torch.float16 if half else torch.float32
        trust = self.family == "indictrans"

        if self.family == "nllb":
            self._tokenizer = AutoTokenizer.from_pretrained(
                hf_id, src_lang=self.settings["src_lang"], trust_remote_code=trust
            )
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)

        if self.family == "indictrans":
            # IndicTrans2 ships its own pre/post-processing module and needs
            # remote code for both halves of the pipeline.
            self._processor = self._tokenizer
        self._model = (
            AutoModelForSeq2SeqLM.from_pretrained(hf_id, dtype=dtype, trust_remote_code=trust)
            .eval()
            .to(self._device)
        )
        LOGGER.info(
            "loaded %s (%s, %s, %s)",
            hf_id,
            self.family,
            "fp16" if half else "fp32",
            self._device,
        )

    def _forced_start(self) -> int | None:
        """Return the forced decoder start token for language-tagged models."""
        if self.family not in {"nllb", "indictrans"}:
            return None
        token = self.settings["tgt_lang"]
        token_id = self._tokenizer.convert_tokens_to_ids(token)
        unk = getattr(self._tokenizer, "unk_token_id", None)
        if token_id is None or token_id == unk:
            raise RuntimeError(
                f"{self.settings['hf_id']}: target language token {token!r} is not in the vocabulary; "
                "refusing to generate without a forced decoder start"
            )
        return int(token_id)

    def translate(self, texts: Sequence[str], batch_size: int) -> list[str]:
        """Translate Hindi ``texts`` into English, preserving order."""
        import torch

        self._load()
        max_length = int(self.settings.get("max_length", 256))
        num_beams = int(self.settings.get("num_beams", 4))
        forced = self._forced_start()
        outputs: list[str] = []

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            if self.family == "indictrans":
                batch = self._processor.preprocess_batch(
                    batch, src_lang=self.settings["src_lang"], tgt_lang=self.settings["tgt_lang"]
                )
            encoded = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self._device)
            generate_kwargs: dict[str, Any] = {"num_beams": num_beams, "max_length": max_length}
            if forced is not None:
                generate_kwargs["forced_bos_token_id"] = forced
            with torch.inference_mode():
                generated = self._model.generate(**encoded, **generate_kwargs)
            decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
            if self.family == "indictrans":
                decoded = self._processor.postprocess_batch(
                    decoded, lang=self.settings["tgt_lang"]
                )
            outputs.extend(piece.strip() for piece in decoded)
            LOGGER.info("translated %d/%d", min(start + batch_size, len(texts)), len(texts))
        return outputs

    def free(self) -> None:
        """Drop the model and release GPU memory."""
        self._model = None
        self._tokenizer = None
        self._processor = None
        try:
            import torch
        except ImportError:  # pragma: no cover
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_TRANSLATOR: _Translator | None = None


def translate_cached(
    texts: Sequence[str],
    cache_path: Path | str,
    *,
    force: bool = False,
    config: dict[str, Any] | None = None,
    model: str | None = None,
) -> list[str]:
    """Translate ``texts`` to English, reusing and extending a **per-model** cache.

    Only the texts missing from the cache are translated, so adding queries to a
    later task (T3 questions after T2 sentences) costs one extra pass.  Existing
    entries are reused verbatim.

    Args:
        texts: Hindi source sentences.
        cache_path: TSV cache to read and update.  Must be the model-specific
            path (:func:`variant_cache_path`) when ``model`` is not the baseline.
        force: ignore the cache and re-translate every input.
        config: pre-loaded ``configs/models.yaml``.
        model: ``None``/``"opus"`` for the frozen baseline, otherwise a key of
            ``baselines.mt_alternatives``.

    Returns:
        English translations in input order.
    """
    if not texts:
        raise ValueError("texts must not be empty")
    path = Path(cache_path)
    if model not in (None, "opus") and path.name in DEFAULT_CACHE_NAMES:
        raise ValueError(
            f"refusing to use the baseline translation cache {path} for model {model!r}: "
            "the cache records no model id, so this would serve opus translations under the "
            f"new model's name. Use {variant_cache_path(path, model)} instead."
        )
    mapping = {} if force else _read_cache(path)

    missing = [text for text in dict.fromkeys(texts) if text not in mapping]
    if missing:
        global _TRANSLATOR
        settings = resolve_settings(model, config)
        if _TRANSLATOR is None or _TRANSLATOR.settings != settings:
            _TRANSLATOR = _Translator(settings)
        LOGGER.info(
            "%s: %d unique texts, %d missing from cache; translating",
            settings["name"],
            len(set(texts)),
            len(missing),
        )
        translations = _TRANSLATOR.translate(missing, int(settings.get("batch_size", 32)))
        if len(translations) != len(missing):
            raise RuntimeError(f"{len(translations)} translations for {len(missing)} texts")
        for source, translation in zip(missing, translations):
            mapping[source] = translation
        _write_cache(path, mapping)
        LOGGER.info("wrote %s (%d entries)", path, len(mapping))

    return [mapping[text] for text in texts]


def release() -> None:
    """Free the loaded translation model."""
    global _TRANSLATOR
    if _TRANSLATOR is not None:
        _TRANSLATOR.free()
        _TRANSLATOR = None
