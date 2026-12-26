"""All corpus readers, by group, and which of them the training data uses.

Each adapters_<group>.py registers its corpora with registry.corpus(). A
reader gets the corpus directory, the Writers of its splits (prep.py), its
shard, and the keyword arguments in OPTIONS; it adds every recording of its
shard with Writers[split].add().
"""

import adapters_conversation  # noqa: F401
import adapters_farfield_read  # noqa: F401
import adapters_nonspeech  # noqa: F401
import adapters_parliament  # noqa: F401
import adapters_round5  # noqa: F401
import adapters_round6
import adapters_read_vocal  # noqa: F401
import adapters_synthetic  # noqa: F401
from registry import ADAPTERS, DOMAINS  # noqa: F401

# Registered but left out of the training data (Shinji, 2026-11-09).
# Readers of the round 2-4 downloads (2026-12): out of the training data until
# their provenance verdict (data-provenance-check, ALLOW) is given (Shinji 2026-12-03).
AWAITING_PROVENANCE = "no provenance verdict yet (2026-12-03 rule)"
NOT_USED = {
    **{
        c: AWAITING_PROVENANCE
        for c in (
            "ruv",
            "manatts",
            "clartts",
            "tatoeba_audio",
            "raddromur",
            "speechocean762",
            "mc_speech",
            "spjallromur",
        )
    },
    "harpervalleybank": "segment times come from a machine pipeline",
    "dral": "2.6 s speech-only fragments, no boundaries to learn",
    "perit_duplex": "no transcripts or timings",
    "datahive_conv": "no transcripts or timings",
    "pyramic": "5 played sentences in an anechoic room, energy labels",
    "clotho": "unlabelled background speech; voice filter by keywords only",
    "interaction_behavior": "IFADV audio is GPL-2.0 (copyleft, treated as SA)",
    "arabic_speech_corpus": "licence unclear (CC BY 4.0 vs BY-NC-SA mirrors)",
    "children_hri_en": "no consent statement for the children, no transcripts",
    "holoassist": "on hold until the event timing is checked on 3 videos",
    "egomusic": "singing without timed vocal labels",
    "zeroth_korean": "provenance DOWNLOAD_ONLY (Shinji 2026-12-05)",
    "aishell3": "news prompts not identifiable; DOWNLOAD_ONLY (Shinji 2026-12-05)",
    "recanvo": "which vocalization labels are speech is not decided",
    "parlamentparla2": "provenance DOWNLOAD_ONLY (Shinji 2026-12-05)",
}

# Corpora with few groups (speakers) whose short clips are packed: their packs
# hold one group each, so that stage 5 can put a group in dev (packs that mix
# groups join them into one unit; local/v2/splits.py). Other corpora pack
# across groups, which keeps short clips of one-clip groups usable.
PACK_BY_GROUP = {"avp", "clarity_speech"}

# Keyword arguments of the readers.
OPTIONS = {
    # each of small/medium/large: 509 + 700 + 700 h, about 1,900 h in all
    "libriheavy": dict(max_hours=700),
    "mls": dict(
        max_hours={
            "english": 2000,
            **{
                lang: 300
                for lang in (
                    "dutch",
                    "french",
                    "german",
                    "italian",
                    "polish",
                    "portuguese",
                    "spanish",
                )
            },
        }
    ),
}

# Hours of the train split kept per corpus, and per language in the
# multilingual corpora (dev is not capped). prep.py divides them by the
# number of shards.
MAX_HOURS = 2000
MAX_HOURS_PER_CORPUS = {"babycry": 50}
MAX_HOURS_PER_LANG = {
    corpus: 300
    for corpus in ("commonvoice", "fleurs", "minds14", "commonlanguage", "waxal")
}
MAX_HOURS_PER_LANG["commonvoice_13_0"] = adapters_round6.CV13_HOURS_PER_LANG


# Corpora of the training lists on 2026-12-05. They stay in training without a
# provenance sheet decided by Shinji; the conf/data_v2_2_clean*.conf files still
# exclude some of them. A corpus not listed here enters training only with an
# ALLOW sheet decided by Shinji (Shinji 2026-12-05).
ESTABLISHED = frozenset("""
    adl_ambient aishell3 avp babycry basque_parliament bcn_night bcp berst birdvox
    bsd10k bsd10k_quiet bsd35k_cs bsd35k_cs_quiet cavemove chime3_background
    clarity_speech commonlanguage commonvoice coughvid crowdioset
    dcase2025_bioacoustic dcase_bioacoustic designed_vocalizations droneaudioset
    fleurs fsd50k fsd50k_quiet fsd50k_vocal fsdnoisy18k fuss german_kinect
    harpervalleybank_a indic_diarbench kallaama keyboard_sound keyboard_sound_quiet
    ksc libriheavy librispeech libriwasn locata lsx malromur maptask marmosetvox
    mcvampire minds14 mls musan musan_noise nb_samtale npsc openmic2018 openyap
    parczech4speech parlamentparla2 peoples_speech_clean primock57 realised realman
    rixvox2 ruls samromur samromur_children simsamu slakh2100 speech_commands
    speech_commands_background starss23 stortinget_ssc synth_lownoise
    vocal_imitation vocalsketch voices voxpopuli_en waxal
    """.split())

# Directory of the provenance sheets (<name>.json of data-provenance-check).
SHEETS_ENV = "VAD_PROVENANCE_SHEETS"


def shinji_allow(name: str, sheets=None) -> bool:
    """Return True if the sheet of a corpus is ALLOW and decided by Shinji.

    The sheet is <sheets>/<corpus directory>.json, else <sheets>/<name>.json.
    Without a sheets directory, or without a sheet, the answer is False.
    """
    import json
    import os
    from pathlib import Path

    sheets = sheets or os.environ.get(SHEETS_ENV)
    if not sheets:
        return False
    for stem in (ADAPTERS[name].directory, name):
        path = Path(sheets, f"{stem}.json")
        if stem and path.is_file():
            d = json.loads(path.read_text(encoding="utf-8"))
            by = d.get("decided_by") or ""
            return d.get("verdict") == "ALLOW" and by.startswith("Shinji")
    return False


def training_corpora(sheets=None):
    """Registered corpora that the training data uses, sorted.

    A corpus is used if it is not in NOT_USED and is in ESTABLISHED or has an
    ALLOW sheet decided by Shinji (shinji_allow).
    """
    ready = set(ADAPTERS) - set(NOT_USED)
    return sorted(c for c in ready if c in ESTABLISHED or shinji_allow(c, sheets))
