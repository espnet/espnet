import pytest
import torch
from packaging.version import Version

from espnet2.asr.frontend.s3prl import S3prlFrontend


def test_frontend_init():
    frontend = S3prlFrontend(
        fs=16000,
        frontend_conf=dict(upstream="mel"),
    )
    assert frontend.frontend_type == "s3prl"
    assert frontend.output_size() > 0


def test_frontend_output_size():
    frontend = S3prlFrontend(
        fs=16000,
        frontend_conf=dict(upstream="mel"),
        download_dir="./hub",
    )

    wavs = torch.randn(2, 1600)
    lengths = torch.LongTensor([1600, 1600])
    feats, _ = frontend(wavs, lengths)
    assert feats.shape[-1] == frontend.output_size()


@pytest.mark.parametrize(
    "fs, frontend_conf, multilayer_feature, layer",
    [
        (16000, dict(upstream="mel"), True, -1),
        (16000, dict(upstream="mel"), False, -1),
        (16000, dict(upstream="mel", tile_factor=1), False, -1),
        (16000, dict(upstream="mel"), False, 0),
    ],
)
def test_frontend_backward(fs, frontend_conf, multilayer_feature, layer):
    frontend = S3prlFrontend(
        fs=fs,
        frontend_conf=frontend_conf,
        download_dir="./hub",
        multilayer_feature=multilayer_feature,
        layer=layer,
    )
    wavs = torch.randn(2, 1600, requires_grad=True)
    lengths = torch.LongTensor([1600, 1600])
    feats, f_lengths = frontend(wavs, lengths)
    feats.sum().backward()


@pytest.mark.parametrize(
    "upstream, name",
    [("hf_wav2vec2_custom", "Wav2Vec2"), ("hf_hubert_custom", "Hubert")],
)
@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_last_hidden_state_is_the_encoder_output(
    tmp_path, upstream, name, stable_layer_norm
):
    """The last layer feature includes the final layer norm of the encoder."""
    transformers = pytest.importorskip("transformers")
    version = Version(transformers.__version__)
    if stable_layer_norm and Version("5.16") <= version < Version("5.18"):
        pytest.skip("These versions do not read config.tie_last_hidden_states")
    config = getattr(transformers, f"{name}Config")(
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=16,
        conv_dim=[8],
        conv_stride=[320],
        conv_kernel=[400],
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
        do_stable_layer_norm=stable_layer_norm,
        feat_extract_norm="layer",
    )
    getattr(transformers, f"{name}Model")(config).save_pretrained(tmp_path)
    transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(
        tmp_path
    )
    frontend = S3prlFrontend(
        frontend_conf=dict(upstream=upstream, path_or_url=str(tmp_path))
    ).eval()
    with torch.no_grad():
        output = frontend.upstream.upstream.model(
            torch.randn(2, 1600), output_hidden_states=True
        )
    torch.testing.assert_close(output.hidden_states[-1], output.last_hidden_state)
