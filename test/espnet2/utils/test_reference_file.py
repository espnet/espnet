import pytest

from espnet2.utils.reference_file import find_reference_file, get_basename

GT_FILES = [f"/gt/utt{i}.wav" for i in range(1, 13)]


def test_get_basename():
    assert get_basename("/a/b.c/utt1.x.wav") == "utt1.x"


@pytest.mark.parametrize("gen_dir", ["gen", "utt12_test"])
@pytest.mark.parametrize("suffix", ["", "_gen"])
@pytest.mark.parametrize("i", [1, 2, 10, 12])
def test_find_reference_file(gen_dir, suffix, i):
    gen_path = f"/{gen_dir}/utt{i}{suffix}.flac"
    assert find_reference_file(gen_path, GT_FILES) == f"/gt/utt{i}.wav"


@pytest.mark.parametrize(
    "gt_files", [[], ["/gt/utt2.wav"], ["/a/utt1.wav", "/b/utt1.wav"]]
)
def test_find_reference_file_without_a_unique_match(gt_files):
    with pytest.raises(ValueError, match="utt1.wav"):
        find_reference_file("/gen/utt1.wav", gt_files)
