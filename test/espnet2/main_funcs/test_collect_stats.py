import numpy as np
import pytest
import torch

from espnet2.asr.frontend.default import DefaultFrontend
from espnet2.main_funcs.collect_stats import _utterance, collect_stats
from espnet2.train.abs_espnet_model import AbsESPnetModel


class FrontendModel(AbsESPnetModel):
    """Model whose collect_feats runs an STFT/mel frontend.

    In a padded batch, the last frames of a short utterance see the padding.
    """

    def __init__(self):
        super().__init__()
        self.frontend = DefaultFrontend(fs=16000, n_fft=64, hop_length=16, n_mels=8)

    def forward(self, speech, speech_lengths, **kwargs):
        raise NotImplementedError

    def collect_feats(self, speech, speech_lengths, **kwargs):
        feats, feats_lengths = self.frontend(speech, speech_lengths)
        return {"feats": feats, "feats_lengths": feats_lengths}


def _batches(speech, groups):
    """(keys, padded batch) for each group of keys."""
    out = []
    for keys in groups:
        lengths = torch.tensor([len(speech[k]) for k in keys])
        padded = torch.zeros(len(keys), int(lengths.max()))
        for i, k in enumerate(keys):
            padded[i, : lengths[i]] = speech[k]
        out.append((keys, {"speech": padded, "speech_lengths": lengths}))
    return out


def _stats(tmp_path, name, speech, groups):
    out = tmp_path / name
    batches = _batches(speech, groups)
    collect_stats(FrontendModel().eval(), batches, batches, out, 0, 10, True)
    return out / "train"


@pytest.mark.execution_timeout(20)
def test_stats_do_not_depend_on_batches(tmp_path):
    torch.manual_seed(0)
    lengths = {"a": 1000, "b": 400, "c": 777, "d": 250, "e": 1300}
    speech = {k: torch.randn(n) for k, n in lengths.items()}
    groupings = {
        "one_per_batch": [["a"], ["b"], ["c"], ["d"], ["e"]],
        "pairs": [["a", "b"], ["c", "d"], ["e"]],
        "other_pairs": [["a", "e"], ["b", "d"], ["c"]],
        "all": [["a", "b", "c", "d", "e"]],
    }
    dirs = {n: _stats(tmp_path, n, speech, g) for n, g in groupings.items()}

    ref = np.load(dirs["one_per_batch"] / "feats_stats.npz")
    assert ref["sum"].dtype == np.float64
    for name, d in dirs.items():
        stats = np.load(d / "feats_stats.npz")
        assert stats["count"] == ref["count"]
        np.testing.assert_allclose(stats["sum"], ref["sum"], rtol=1e-12)
        np.testing.assert_allclose(stats["sum_square"], ref["sum_square"], rtol=1e-12)
        # Lines are in batch order; aggregate_stats_dirs sorts them
        shapes = sorted((d / "speech_shape").read_text().splitlines())
        ref_shapes = (dirs["one_per_batch"] / "speech_shape").read_text()
        assert shapes == sorted(ref_shapes.splitlines())

    # The written features are those of each utterance on its own
    for name, d in dirs.items():
        scp = dict(line.split() for line in (d / "collect_feats/feats.scp").open())
        for k in lengths:
            alone, _ = (
                FrontendModel()
                .eval()
                .frontend(speech[k][None], torch.tensor([lengths[k]]))
            )
            np.testing.assert_array_equal(np.load(scp[k]), alone[0].numpy(), name)


def test_utterance_cuts_padding_and_keeps_other_values():
    batch = {
        "speech": torch.arange(8.0).view(2, 4),
        "speech_lengths": torch.tensor([4, 2]),
        "spk": torch.tensor([[7], [9]]),
        "metrics": {"mos": torch.tensor([1.0, 2.0])},
        "scalar": torch.tensor(3.0),
    }
    one = _utterance(batch, 1, 2)
    assert one["speech"].tolist() == [[4.0, 5.0]]
    assert one["speech_lengths"].tolist() == [2]
    assert one["spk"].tolist() == [[9]]
    assert one["metrics"] is batch["metrics"]
    assert one["scalar"] is batch["scalar"]


@pytest.mark.execution_timeout(20)
def test_multichannel_stats_from_a_training_mode_model(tmp_path):
    """A model left in training mode gives the same stats however jobs split.

    In training mode DefaultFrontend picks a random channel per call, so the
    features would follow the random state; collect_stats runs in eval mode
    (the first channel) and restores the model's mode.
    """
    torch.manual_seed(0)
    lengths = {"a": 900, "b": 400, "c": 700}
    # the channels differ, so a different channel gives different stats
    speech = {
        k: torch.randn(n, 2) * torch.tensor([1.0, 5.0]) for k, n in lengths.items()
    }
    results = []
    # the same keys in two job splits with their own random states; seed 0
    # and seed 1 give a training-mode frontend different channels for a and c
    for groups in ([["a", "b", "c"]], [["a"], ["b"], ["c"]]):
        batches = []
        for keys in groups:
            lens = torch.tensor([lengths[k] for k in keys])
            padded = torch.zeros(len(keys), int(lens.max()), 2)
            for i, k in enumerate(keys):
                padded[i, : lens[i]] = speech[k]
            batches.append((keys, {"speech": padded, "speech_lengths": lens}))
        model = FrontendModel().train()
        np.random.seed(len(results))  # a job's own random state
        out = tmp_path / str(len(results))
        collect_stats(model, batches, batches, out, 0, 10, False)
        assert model.training
        results.append(np.load(out / "train" / "feats_stats.npz"))
    np.testing.assert_allclose(results[0]["sum"], results[1]["sum"], rtol=1e-12)


def test_speaker_model_stats_over_utterances_of_different_lengths(tmp_path):
    """ESPnetSpeakerModel.collect_feats returns frame counts with the feats.

    Utterances are extracted one at a time, so their frame counts differ; the
    stats count every frame.
    """
    from espnet2.asr.frontend.melspec_torch import MelSpectrogramTorch
    from espnet2.spk.encoder.ecapa_tdnn_encoder import EcapaTdnnEncoder
    from espnet2.spk.espnet_model import ESPnetSpeakerModel
    from espnet2.spk.loss.aamsoftmax import AAMSoftmax
    from espnet2.spk.pooling.chn_attn_stat_pooling import ChnAttnStatPooling
    from espnet2.spk.projector.rawnet3_projector import RawNet3Projector

    frontend = MelSpectrogramTorch(n_mels=16)
    encoder = EcapaTdnnEncoder(16, model_scale=2, ndim=16, output_size=24)
    pooling = ChnAttnStatPooling(input_size=24)
    projector = RawNet3Projector(input_size=pooling.output_size(), output_size=8)
    model = ESPnetSpeakerModel(
        frontend=frontend,
        specaug=None,
        normalize=None,
        encoder=encoder,
        pooling=pooling,
        projector=projector,
        loss=AAMSoftmax(nout=8, nclasses=4, margin=0.3, scale=15),
    )
    torch.manual_seed(0)
    lens = torch.tensor([8000, 5000])
    speech = torch.zeros(2, 8000)
    speech[0] = torch.randn(8000)
    speech[1, :5000] = torch.randn(5000)
    batches = [(["a", "b"], {"speech": speech, "speech_lengths": lens})]
    collect_stats(model, batches, batches, tmp_path, 0, 10, False)
    stats = np.load(tmp_path / "train" / "feats_stats.npz")
    frames = sum(
        frontend(speech[i : i + 1, : lens[i]], lens[i : i + 1])[0].shape[1]
        for i in range(2)
    )
    assert stats["count"] == frames
