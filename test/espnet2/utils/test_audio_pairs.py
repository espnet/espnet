import pytest

from espnet2.utils.audio_pairs import pair_audio_files, read_audio_paths


def _make_dir(path, names):
    path.mkdir()
    for name in names:
        (path / name).parent.mkdir(exist_ok=True)
        (path / name).touch()
    return str(path)


def _make_scp(path, paths):
    path.write_text("".join(f"{k} {v}\n" for k, v in paths.items()))
    return str(path)


def test_read_audio_paths_from_directory(tmp_path):
    root = _make_dir(tmp_path / "wav", ["utt1.wav", "sub/utt2.flac", "wav.scp"])
    assert read_audio_paths(root) == {
        "utt1": f"{root}/utt1.wav",
        "utt2": f"{root}/sub/utt2.flac",
    }


def test_read_audio_paths_with_two_files_for_one_id(tmp_path):
    root = _make_dir(tmp_path / "wav", ["utt1.wav", "utt1.flac"])
    with pytest.raises(ValueError, match="utt1 has two files"):
        read_audio_paths(root)


def test_read_audio_paths_with_pipe(tmp_path):
    scp = _make_scp(tmp_path / "wav.scp", {"utt1": "a.wav", "utt2": "cat b.wav |"})
    with pytest.raises(ValueError, match="pipe"):
        read_audio_paths(scp)


def test_pair_audio_files_uses_the_ids_of_wav_scp(tmp_path):
    # File names do not have to contain the ID. utt1 is also a part of utt10.
    gen = _make_scp(tmp_path / "gen.scp", {"utt10": "utt1/a.wav", "utt1": "b.wav"})
    gt = _make_scp(tmp_path / "gt.scp", {"utt1": "c", "utt10": "d", "utt2": "e"})
    assert pair_audio_files(gen, gt) == [
        ("utt1", "b.wav", "c"),
        ("utt10", "utt1/a.wav", "d"),
    ]


def test_pair_audio_files_from_directories(tmp_path):
    names = [f"{i}.wav" for i in range(1, 13)]
    gen = _make_dir(tmp_path / "decode_12", names)
    gt = _make_dir(tmp_path / "gt", names)
    assert pair_audio_files(gen, gt) == [
        (i, f"{gen}/{i}.wav", f"{gt}/{i}.wav") for i in sorted(map(str, range(1, 13)))
    ]


def test_pair_audio_files_without_ground_truth(tmp_path):
    gen = _make_scp(tmp_path / "gen.scp", {"utt1": "a", "utt10": "b"})
    gt = _make_scp(tmp_path / "gt.scp", {"utt1": "c", "utt2": "d"})
    with pytest.raises(ValueError, match="The first one is utt10"):
        pair_audio_files(gen, gt)


def test_pair_audio_files_without_generated_files(tmp_path):
    gen = _make_dir(tmp_path / "gen", [])
    gt = _make_dir(tmp_path / "gt", ["utt1.wav"])
    with pytest.raises(FileNotFoundError):
        pair_audio_files(gen, gt)
