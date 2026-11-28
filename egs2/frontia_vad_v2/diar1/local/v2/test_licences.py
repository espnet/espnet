"""Tests of the per-file licence filter (adapters_nonspeech.licence_ok, MUSAN LICENSE).

python3 -m pytest local/v2/test_licences.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters_nonspeech import (  # noqa: E402
    _musan_licences,
    licence_ok,
    musan_licence_table,
)


@pytest.mark.parametrize(
    "text",
    [
        "CC BY 3.0",
        "Attribution 3.0 Unported (CC BY 3.0)",
        "License: Attribution 3.0",
        "Creative Commons Attribution License.",
        "License:Public Domain",
        "All selected recordings were marked as in the Public Domain",
        "http://creativecommons.org/publicdomain/zero/1.0/",
        "https://creativecommons.org/licenses/by/4.0/",
    ],
)
def test_permissive(text):
    assert licence_ok(text)


@pytest.mark.parametrize(
    "text",
    [
        "CC BY-SA 4.0",
        "License:CC BY-SA 3.0 DE",
        "Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)",
        "is licensed under a Attribution-Share Alike 3.0 United States License.",
        "Attribution Share-Alike",
        "Attribution-NoDerivs 3.0 Unported (CC BY-ND 3.0)",
        "Attribution No Derivatives",
        "Attribution-NonCommercial 4.0",
        "Attribution Non Commercial",
        "http://creativecommons.org/licenses/by-nc/3.0/",
        "https://creativecommons.org/licenses/by-sa/3.0/",
        "https://creativecommons.org/licenses/sampling+/1.0/",
        "",
        "All rights reserved",
    ],
)
def test_not_permissive(text):
    assert not licence_ok(text)


LICENSE = """CC BY 3.0
http://example.org/whole-directory
==============================================================================
music-x-0001
"Title one" (by A)
music-x-0002
"Title two" (by B)
==============================================================================
music-x-0003
"Title three" (by C)
Selections by D is licensed under a Attribution-Share Alike 3.0 United States License.
http://example.org/d
==============================================================================
music-x-0004
Attribution-NoDerivs 3.0 Unported (CC BY-ND 3.0)
==============================================================================
music-x-0005
License:Public Domain
http://example.org/pd
"""


def test_musan_blocks(tmp_path):
    lic = tmp_path / "LICENSE"
    lic.write_text(LICENSE)
    stems = [
        "music-x-0001",
        "music-x-0002",
        "music-x-0003",
        "music-x-0004",
        "music-x-0005",
        "music-x-0099",
    ]
    table = musan_licence_table(lic, stems)
    # an id block without a licence line takes the directory's licence and URL
    assert table["music-x-0001"] == ("CC BY 3.0", "http://example.org/whole-directory")
    assert table["music-x-0003"][1] == "http://example.org/d"
    assert table["music-x-0099"] == ("", "")  # in no block: no licence
    ok = _musan_licences(lic, stems)
    assert ok == {
        "music-x-0001": True,
        "music-x-0002": True,
        "music-x-0003": False,  # "Share Alike" with a space
        "music-x-0004": False,
        "music-x-0005": True,
        "music-x-0099": False,
    }


def test_musan_whole_directory_licence(tmp_path):
    lic = tmp_path / "LICENSE"
    lic.write_text(
        "All selected recordings were marked as in the Public Domain\n"
        "on Free Sound (url: https://www.freesound.org/).\n"
    )
    ok = _musan_licences(lic, ["noise-free-sound-0001"])
    assert ok == {"noise-free-sound-0001": True}
    lic_text, url = musan_licence_table(lic, ["a"])["a"]
    assert url == "https://www.freesound.org/" and "\n" not in lic_text
    assert _musan_licences(tmp_path / "missing", ["a"]) == {"a": False}


# Per-file licences of the real MUSAN LICENSE files (2016 release), counted file by
# file: (CC BY or PD files, files with SA, ND or no licence). Set MUSAN_ROOT to the
# directory holding music/ and noise/ to run it.
MUSAN_EXPECTED = {
    "music/fma": (85, 43),  # 78 BY + 7 PD; SA 37, ND 2, none 4
    "music/fma-western-art": (58, 35),  # 29 BY + 29 PD; SA 26 ("Share Alike"), none 9
    "music/hd-classical": (19, 56),  # 1 BY + 18 PD; SA 56
    "music/jamendo": (
        18,
        199,
    ),  # 18 BY; SA 165 (0047-0055: "Zero Gravity"), ND 28, none 6
    "music/rfm": (147, 0),  # CC BY 3.0 for the whole directory
    "noise/free-sound": (843, 0),  # public domain
    "noise/sound-bible": (86, 1),  # 66 BY + 20 PD; noise-sound-bible-0000 has no block
}


@pytest.mark.skipif(
    not __import__("os").environ.get("MUSAN_ROOT"), reason="set MUSAN_ROOT"
)
@pytest.mark.parametrize("sub", sorted(MUSAN_EXPECTED))
def test_real_musan_licences(sub):
    import os

    d = Path(os.environ["MUSAN_ROOT"]) / sub
    stems = [p.stem for p in d.glob("*.wav")]
    ok = _musan_licences(d / "LICENSE", stems)
    kept = sum(ok.values())
    assert (kept, len(stems) - kept) == MUSAN_EXPECTED[sub]


@pytest.mark.parametrize(
    "text, cls",
    [
        ("from Zero Gravity -2010 mix- by BS", "unknown"),
        ("Air [ BS - Remix ]", "unknown"),
        ("Some Song by Some Artist", "unknown"),
        ("http://creativecommons.org/publicdomain/zero/1.0/", "PD/CC0"),
        ("CC0 1.0 Universal", "PD/CC0"),
        # OpenMIC-2018 licence fields are the Creative Commons badge URLs
        ("http://i.creativecommons.org/p/zero/1.0/88x31.png", "PD/CC0"),
        ("http://i.creativecommons.org/l/publicdomain/88x31.png", "PD/CC0"),
        ("Zero", "unknown"),
        ("CC-BY 4.0", "BY"),
        ("Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)", "SA"),
    ],
)
def test_licence_class_ignores_titles(text, cls):
    from adapters_nonspeech import licence_class

    assert licence_class(text) == cls


# music/jamendo/LICENSE, the block of music-jamendo-0047 .. 0055 (id lines with
# trailing spaces as in the file); its title line was taken as the licence before
JAMENDO_BLOCK = (
    "=" * 78
    + """
music-jamendo-0048
Andromeda
music-jamendo-0049
Blue Sky
music-jamendo-0050
Cosmic
music-jamendo-0051
Dreams
music-jamendo-0052
Escape
music-jamendo-0053
Forever
music-jamendo-0054
Galaxy
music-jamendo-0055
Horizon
Air [ BS - Remix ]
music-jamendo-0047
from Zero Gravity -2010 mix- by BS
Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)
https://www.jamendo.com/en/list/a73592/zero-gravity-2010-mix
==============================================================================
music-jamendo-0100
Other
Attribution 3.0 Unported (CC BY 3.0)
https://www.jamendo.com/en/list/a1/other
"""
)


def test_most_restrictive_line_of_a_block_wins(tmp_path):
    lic = tmp_path / "LICENSE"
    lic.write_text(JAMENDO_BLOCK)
    stems = [f"music-jamendo-{i:04d}" for i in range(47, 56)] + ["music-jamendo-0100"]
    table = musan_licence_table(lic, stems)
    ok = _musan_licences(lic, stems)
    for s in stems[:9]:
        assert table[s][0] == "Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)", s
        assert table[s][1].startswith("https://www.jamendo.com/"), s
        assert not ok[s], s
    assert ok["music-jamendo-0100"]


def test_maptask_labels_fail_the_audit():
    """Map Task labels come from CC BY-NC-SA annotations, so its clips fail."""
    import licence_audit as la

    out = la.clip_licences(None, "maptask", "", "CC BY 4.0", ["q1ec1.mix.wav"])
    assert [c for _, _, c in out] == ["NC"]
    assert "NC" not in la.OK


def test_musan_block_with_only_a_restrictive_url_keeps_it(tmp_path):
    # a block whose licence is given only by its URL must not take the directory's
    # permissive licence
    lic = tmp_path / "LICENSE"
    lic.write_text(
        "CC BY 3.0\nhttp://creativecommons.org/licenses/by/3.0/\n"
        + "=" * 78
        + "\nmusic-x-0001\nSome Title\n"
        "http://creativecommons.org/licenses/by-nc-sa/3.0/\n"
        + "=" * 78
        + "\nmusic-x-0002\nOther Title\n"
    )
    ok = _musan_licences(lic, ["music-x-0001", "music-x-0002"])
    assert ok == {"music-x-0001": False, "music-x-0002": True}
