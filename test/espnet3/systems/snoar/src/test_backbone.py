import huggingface_hub
import pytest
import torch
import torch.nn as nn

from espnet3.systems.snoar.src.backbone import EnhNet, resolve_model_dir

BUNDLE = [
    "README.md",
    "meta.yaml",
    "conf/inference.yaml",
    "exp/seed/export/config.yaml",
    "exp/seed/export/model.pth",
    "exp/seed/export/snoar.yaml",
]


def _fake_hub(monkeypatch, files, root):
    calls = {}

    def snapshot_download(repo, allow_patterns=None):
        calls["patterns"] = allow_patterns
        return str(root)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo: files)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls


def test_resolve_model_dir_finds_the_export_of_a_bundle(monkeypatch, tmp_path):
    calls = _fake_hub(monkeypatch, BUNDLE, tmp_path)
    assert resolve_model_dir("espnet/seed") == str(tmp_path / "exp/seed/export")
    assert calls["patterns"] == ["exp/seed/export/*"]


def test_resolve_model_dir_finds_a_root_export(monkeypatch, tmp_path):
    files = ["snoar.yaml", "config.yaml", "model.pth"]
    calls = _fake_hub(monkeypatch, files, tmp_path)
    assert resolve_model_dir("espnet/seed") == str(tmp_path)
    assert calls["patterns"] == ["*"]


def test_resolve_model_dir_leaves_local_dirs_and_espnet2_tags(monkeypatch, tmp_path):
    assert resolve_model_dir(str(tmp_path)) == str(tmp_path)
    _fake_hub(monkeypatch, ["meta.yaml", "exp/enh_train/valid.acc.pth"], tmp_path)
    assert resolve_model_dir("someone/espnet2_model") == "someone/espnet2_model"


def test_resolve_model_dir_rejects_two_exports(monkeypatch, tmp_path):
    files = BUNDLE + ["other/snoar.yaml", "other/model.pth"]
    _fake_hub(monkeypatch, files, tmp_path)
    with pytest.raises(ValueError, match="several exported models"):
        resolve_model_dir("espnet/seed")


class _StagedEnh(nn.Module):
    """A fake ESPnet2 model whose ``forward_enhance`` returns given outputs."""

    num_spk = 2

    def __init__(self, nested):
        super().__init__()
        self.nested = nested
        self.scale = nn.Parameter(torch.ones(()))

    def forward_enhance(self, wav, lengths, **kwargs):
        stages = [[wav * self.scale * (10 * s + j) for j in (1, 2)] for s in (1, 2)]
        # outputs one sample too long, as some decoders pad; EnhNet trims
        stages = [[torch.nn.functional.pad(o, (0, 1)) for o in st] for st in stages]
        return (stages if self.nested else stages[-1]), lengths, {}


@pytest.mark.parametrize("nested", [True, False])
def test_enh_net_takes_the_last_stage(nested):
    net = EnhNet(_StagedEnh(nested), {"separator": "fake"})
    x = torch.randn(3, 50)
    out = net(x)
    assert out.shape == (3, 2, 50)
    assert torch.allclose(out[:, 0], 21 * x) and torch.allclose(out[:, 1], 22 * x)


def test_enh_net_rejects_bad_inputs():
    with pytest.raises(ValueError, match="expected none, uniform"):
        EnhNet(_StagedEnh(True), {}, mix_consistency="bogus")
    with pytest.raises(ValueError, match="expects \\(batch, samples\\)"):
        EnhNet(_StagedEnh(True), {})(torch.randn(50))
