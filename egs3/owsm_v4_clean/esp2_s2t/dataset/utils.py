"""OWSM symbol tables and the cache schema shared by every sub-dataset.

Port of ``egs2/owsm_v1/s2t1/local/utils.py``; the utterance packing it also
holds lives in :mod:`.utterances`.

One thing the v1 script does not cover: OWSM v3 onwards rewrites the language
tag in the *text* stream to ISO 639-3 (``egs2/owsm_v3/s2t1/local/filter_lang_id.py``)
while the utterance id keeps the two-letter code minted earlier by
``merge_short_utterances``. A v4 row therefore reads::

    MuST-C_v1.2_ted_767_000012750_000041270_en_asr   <eng><asr><0.00> I'm going...

:func:`format_lang_token` and :func:`format_task_token` produce the text-side
spelling; utterance ids must keep using the corpus's own code.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

SYMBOL_NA: str = "<na>"
SYMBOL_NOSPEECH: str = "<nospeech>"
SPEECH_MAX_LEN: float = 30
SPEECH_RESOLUTION: float = 0.02

SYMBOLS_TIME: List[str] = [
    "<notimestamps>",
    *[
        f"<{i * SPEECH_RESOLUTION:.2f}>"
        for i in range(round(SPEECH_MAX_LEN / SPEECH_RESOLUTION) + 1)
    ],
]

# Copied from OpenAI Whisper's tokenizer.py, via egs2/owsm_v1/s2t1/local/utils.py.
LANGUAGES = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
}

# Frozen rather than derived. Upstream builds this from the `iso639` package
# (egs2/owsm_v3/s2t1/local/utils.py:143-153), which needs a git clone, and its
# final `TO_ISO_LANGUAGE_CODE[k] = lang.part3` runs unconditionally -- so the
# `jw` and `my` special cases are overwritten by whatever `lang` the previous
# iteration left behind. The values here are the intended ones.
#
# 89 of these are confirmed against two independent OWSM releases: the local
# owsm_data_v3.2/nlsyms.txt and the published espnet/owsm_v3 bpe.model. Both
# carry the expanded language inventory, and both agree exactly on what is
# missing, so the remaining nine (ms la sq yi fo sa bo mg haw) are languages no
# released OWSM emits rather than mappings in doubt. `no` is the one the oracles
# actually settle: both ship <nob> and <nno> but not the macrolanguage <nor>,
# so Norwegian is Bokmal here.
TO_ISO_LANGUAGE_CODE = {
    "en": "eng",
    "zh": "zho",
    "de": "deu",
    "es": "spa",
    "ru": "rus",
    "ko": "kor",
    "fr": "fra",
    "ja": "jpn",
    "pt": "por",
    "tr": "tur",
    "pl": "pol",
    "ca": "cat",
    "nl": "nld",
    "ar": "ara",
    "sv": "swe",
    "it": "ita",
    "id": "ind",
    "hi": "hin",
    "fi": "fin",
    "vi": "vie",
    "he": "heb",
    "uk": "ukr",
    "el": "ell",
    "ms": "msa",
    "cs": "ces",
    "ro": "ron",
    "da": "dan",
    "hu": "hun",
    "ta": "tam",
    "no": "nob",
    "th": "tha",
    "ur": "urd",
    "hr": "hrv",
    "bg": "bul",
    "lt": "lit",
    "la": "lat",
    "mi": "mri",
    "ml": "mal",
    "cy": "cym",
    "sk": "slk",
    "te": "tel",
    "fa": "fas",
    "lv": "lav",
    "bn": "ben",
    "sr": "srp",
    "az": "aze",
    "sl": "slv",
    "kn": "kan",
    "et": "est",
    "mk": "mkd",
    "br": "bre",
    "eu": "eus",
    "is": "isl",
    "hy": "hye",
    "ne": "nep",
    "mn": "mon",
    "bs": "bos",
    "kk": "kaz",
    "sq": "sqi",
    "sw": "swa",
    "gl": "glg",
    "mr": "mar",
    "pa": "pan",
    "si": "sin",
    "km": "khm",
    "sn": "sna",
    "yo": "yor",
    "so": "som",
    "af": "afr",
    "oc": "oci",
    "ka": "kat",
    "be": "bel",
    "tg": "tgk",
    "sd": "snd",
    "gu": "guj",
    "am": "amh",
    "yi": "yid",
    "lo": "lao",
    "uz": "uzb",
    "fo": "fao",
    "ht": "hat",
    "ps": "pus",
    "tk": "tuk",
    "nn": "nno",
    "mt": "mlt",
    "sa": "san",
    "lb": "ltz",
    "my": "mya",
    "bo": "bod",
    "tl": "tgl",
    "mg": "mlg",
    "as": "asm",
    "tt": "tat",
    "haw": "haw",
    "ln": "lin",
    "ha": "hau",
    "ba": "bak",
    "jw": "jav",
    "su": "sun",
}


# The languages the published owsm_v4_medium_1B model carries, in its own order
# (alphabetical by ISO 639-3). Frozen rather than derived: the token ids a model
# trains with depend on this order, and no script in the repo emits it -- v1's
# generate_nlsyms.py spells languages with two-letter Whisper keys instead.
LANGUAGES_ISO: List[str] = [
    "abk",
    "afr",
    "amh",
    "ara",
    "asm",
    "ast",
    "aze",
    "bak",
    "bas",
    "bel",
    "ben",
    "bos",
    "bre",
    "bul",
    "cat",
    "ceb",
    "ces",
    "chv",
    "ckb",
    "cmn",
    "cnh",
    "cym",
    "dan",
    "deu",
    "dgd",
    "div",
    "ell",
    "eng",
    "epo",
    "est",
    "eus",
    "fas",
    "fil",
    "fin",
    "fra",
    "frr",
    "ful",
    "gle",
    "glg",
    "grn",
    "guj",
    "hat",
    "hau",
    "heb",
    "hin",
    "hrv",
    "hsb",
    "hun",
    "hye",
    "ibo",
    "ina",
    "ind",
    "isl",
    "ita",
    "jav",
    "jpn",
    "kab",
    "kam",
    "kan",
    "kat",
    "kaz",
    "kea",
    "khm",
    "kin",
    "kir",
    "kmr",
    "kor",
    "lao",
    "lav",
    "lga",
    "lin",
    "lit",
    "ltz",
    "lug",
    "luo",
    "mal",
    "mar",
    "mas",
    "mdf",
    "mhr",
    "mkd",
    "mlt",
    "mon",
    "mri",
    "mrj",
    "mya",
    "myv",
    "nan",
    "nep",
    "nld",
    "nno",
    "nob",
    "npi",
    "nso",
    "nya",
    "oci",
    "ori",
    "orm",
    "ory",
    "pan",
    "pol",
    "por",
    "pus",
    "quy",
    "roh",
    "ron",
    "rus",
    "sah",
    "sat",
    "sin",
    "skr",
    "slk",
    "slv",
    "sna",
    "snd",
    "som",
    "sot",
    "spa",
    "srd",
    "srp",
    "sun",
    "swa",
    "swe",
    "swh",
    "tam",
    "tat",
    "tel",
    "tgk",
    "tgl",
    "tha",
    "tig",
    "tir",
    "tok",
    "tpi",
    "tsn",
    "tuk",
    "tur",
    "twi",
    "uig",
    "ukr",
    "umb",
    "urd",
    "uzb",
    "vie",
    "vot",
    "wol",
    "xho",
    "yor",
    "yue",
    "zho",
    "zul",
]

# The translation directions v4 defines. Far fewer than the languages, because
# most are source-only. A corpus offering a target outside this list cannot be
# tokenized by a v4 vocabulary.
ST_TARGETS_ISO: List[str] = [
    "ara",
    "cat",
    "ces",
    "cym",
    "deu",
    "eng",
    "est",
    "fas",
    "fra",
    "ind",
    "ita",
    "jpn",
    "lav",
    "mon",
    "nld",
    "por",
    "ron",
    "rus",
    "slv",
    "spa",
    "swe",
    "tam",
    "tur",
    "vie",
    "zho",
]


#: Lets _convert_to_iso3() pass an ISO 639-3 code straight through.
_ISO_CODES = frozenset(LANGUAGES_ISO)

#: The columns every sub-dataset writes to its cache, in this order.
CACHE_COLUMNS = (
    "utt_id",
    "wav_path",
    "start_time",
    "end_time",
    "lang",
    "task",
    "tgt_lang",
    "text",
    "text_prev",
    "text_ctc",
)


def _convert_to_iso3(code: str) -> str:
    """Return the ISO 639-3 code the text stream uses for ``code``.

    An ISO 639-3 code passes straight through, so a sub-dataset whose corpus
    labels data in ISO form needs no entry in the two-letter table -- which is
    what keeps a new corpus confined to its own directory.
    """
    if code in _ISO_CODES:
        return code
    try:
        return TO_ISO_LANGUAGE_CODE[code]
    except KeyError:
        raise ValueError(f"No ISO 639-3 code for language {code!r}") from None


def format_lang_token(code: str) -> str:
    """Return the text-stream language token for a corpus language code.

    Args:
        code: A two-letter Whisper code such as ``"en"``, or an ISO 639-3
            code, which passes through.

    Returns:
        The token, such as ``"<eng>"``.

    Raises:
        ValueError: If ``code`` has no ISO 639-3 mapping.

    Examples:
        >>> format_lang_token("en")
        '<eng>'
    """
    return f"<{_convert_to_iso3(code)}>"


def format_task_token(task: str, target: Optional[str] = None) -> str:
    """Return the text-stream task token.

    Args:
        task: ``"asr"`` or ``"st"``.
        target: The translation target language, required for ``"st"``.

    Returns:
        ``"<asr>"``, or ``"<st_<iso3>>"`` for a translation.

    Raises:
        ValueError: If ``task`` is unknown, or ``"st"`` has no target.

    Examples:
        >>> format_task_token("asr")
        '<asr>'
        >>> format_task_token("st", "de")
        '<st_deu>'
    """
    if task == "asr":
        return "<asr>"
    if task != "st":
        raise ValueError(f"Unknown task {task!r}; expected 'asr' or 'st'")
    if target is None:
        raise ValueError("task='st' requires a target language")
    return f"<st_{_convert_to_iso3(target)}>"


def list_nlsyms() -> List[str]:
    """Return the OWSM special symbols, in the order the vocabulary wants them.

    Reproduces the published owsm_v4_medium_1B inventory exactly -- 1681
    symbols: ``<na>``, ``<nospeech>``, 151 languages, ``<asr>``, 25 translation
    directions, and 1502 timestamps. A test asserts set equality and ordering
    against that model, so this cannot drift from it silently.

    Giving the full inventory rather than only what the wired-up corpora emit is
    deliberate: adding a corpus should mean adding a directory under
    ``sub_datasets/`` and nothing else. A vocabulary sized to today's corpora
    would have to be rebuilt, and every model retrained, the first time a corpus
    arrived with a language it had never seen.

    Returns:
        The 1681 symbols, in vocabulary order.

    Examples:
        >>> list_nlsyms()[:3]
        ['<na>', '<nospeech>', '<abk>']
    """
    return [
        SYMBOL_NA,
        SYMBOL_NOSPEECH,
        *[f"<{code}>" for code in LANGUAGES_ISO],
        "<asr>",
        *[f"<st_{code}>" for code in ST_TARGETS_ISO],
        *SYMBOLS_TIME,
    ]


def check_cache_row(row: dict) -> dict:
    """Return ``row`` unchanged if it carries exactly ``CACHE_COLUMNS``.

    Every sub-dataset writes this one schema, because ``CombinedDataset``
    refuses a mixture whose entries yield different sample keys and a cache
    built with the wrong columns would only fail there -- after the build.

    Args:
        row: One cache row.

    Returns:
        ``row`` itself.

    Raises:
        ValueError: If a column is missing or unexpected.

    Examples:
        >>> check_cache_row({column: "" for column in CACHE_COLUMNS})["text"]
        ''
    """
    missing = sorted(set(CACHE_COLUMNS) - set(row))
    unexpected = sorted(set(row) - set(CACHE_COLUMNS))
    if missing or unexpected:
        raise ValueError(
            "cache row does not match the shared OWSM schema: "
            f"missing {missing}, unexpected {unexpected}"
        )
    return row


def resolve_cache_root(recipe_dir, cache: dict | None, corpus: str) -> Path:
    """Return the ``hf_audio_index`` directory holding ``corpus``' splits.

    Args:
        recipe_dir: Recipe root, used when ``cache_dir`` is relative.
        cache: The recipe's ``cache`` block; ``cache_dir`` defaults to
            ``data/hf``.
        corpus: The sub-dataset's ``cache_subdir``.

    Returns:
        ``<cache_dir>/<corpus>/hf_audio_index``.

    Examples:
        >>> resolve_cache_root(".", {"cache_dir": "/c"}, "librispeech").as_posix()
        '/c/librispeech/hf_audio_index'
    """
    root = Path((cache or {}).get("cache_dir", "data/hf"))
    if not root.is_absolute():
        root = Path(recipe_dir) / root
    return root / corpus / "hf_audio_index"


def load_sub_dataset_config(module: str):
    """Return the ``config.yaml`` beside ``module``, over the shared one.

    The config is read from ``module``'s package and merged over
    ``dataset/config.yaml``, which holds the settings every sub-dataset
    shares.

    Args:
        module: A dotted module name, such as
            ``egs3.owsm_v4_clean.esp2_s2t.dataset.sub_datasets.librispeech.builder``.

    Returns:
        The merged ``DictConfig``, unresolved, or None when the package has
        no ``config.yaml``, so an intermediate base class can be declared
        without one.

    Examples:
        >>> config = load_sub_dataset_config(  # doctest: +SKIP
        ...     "egs3.owsm_v4_clean.esp2_s2t.dataset.sub_datasets.librispeech.builder"
        ... )
        >>> config.builder.expected_fs  # doctest: +SKIP
        16000
    """
    from importlib import resources

    from omegaconf import OmegaConf

    package = module.rsplit(".", 1)[0]
    try:
        resource = resources.files(package).joinpath("config.yaml")
    except Exception:  # noqa: BLE001
        # A subclass defined in __main__, a notebook or a test has no package
        # to look beside. That is not an error: it just has no config.
        return None
    if not resource.is_file():
        return None
    shared = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(shared) as path:
        config = OmegaConf.load(path)
    with resources.as_file(resource) as path:
        return OmegaConf.merge(config, OmegaConf.load(path))
