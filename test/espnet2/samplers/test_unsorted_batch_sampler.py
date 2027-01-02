import pytest

from espnet2.samplers.unsorted_batch_sampler import UnsortedBatchSampler


@pytest.fixture()
def shape_files(tmp_path):
    p1 = tmp_path / "shape1.txt"
    with p1.open("w") as f:
        f.write("a 1000,80\n")
        f.write("b 400,80\n")
        f.write("c 800,80\n")
        f.write("d 789,80\n")
        f.write("e 1023,80\n")
        f.write("f 999,80\n")

    p2 = tmp_path / "shape2.txt"
    with p2.open("w") as f:
        f.write("a 30,30\n")
        f.write("b 50,30\n")
        f.write("c 39,30\n")
        f.write("d 49,30\n")
        f.write("e 44,30\n")
        f.write("f 99,30\n")

    return str(p1), str(p2)


@pytest.mark.parametrize("drop_last", [True, False])
def test_UnsortedBatchSampler(shape_files, drop_last):
    sampler = UnsortedBatchSampler(2, key_file=shape_files[0], drop_last=drop_last)
    list(sampler)


@pytest.mark.parametrize("drop_last", [True, False])
def test_UnsortedBatchSampler_repr(shape_files, drop_last):
    sampler = UnsortedBatchSampler(2, key_file=shape_files[0], drop_last=drop_last)
    print(sampler)


@pytest.mark.parametrize("drop_last", [True, False])
def test_UnsortedBatchSampler_len(shape_files, drop_last):
    sampler = UnsortedBatchSampler(2, key_file=shape_files[0], drop_last=drop_last)
    len(sampler)


def test_UnsortedBatchSampler_splits_each_category_by_its_own_size(tmp_path):
    key_file = tmp_path / "keys.txt"
    category_file = tmp_path / "utt2category.txt"
    keys = ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]
    key_file.write_text("".join(f"{k} x\n" for k in keys))
    category_file.write_text("".join(f"{k} {k[0]}\n" for k in keys))

    sampler = UnsortedBatchSampler(
        2, key_file=str(key_file), utt2category_file=str(category_file)
    )

    assert list(sampler) == [
        ["a1", "a2"],
        ["a3", "a4"],
        ["b1", "b2"],
        ["b3", "b4"],
    ]
