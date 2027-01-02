"""Tests for the checks applied while an untrusted bundle is built."""

from pathlib import Path

import pytest
import yaml

from espnet2.utils.untrusted_bundle import (
    REFUSED_COMPONENTS,
    UntrustedBundleError,
    check_bundle_config,
    check_bundle_file,
    refused_components,
    untrusted_bundle,
)


def test_checks_do_nothing_outside_an_untrusted_bundle(tmp_path):
    check_bundle_file("/etc/hosts")
    check_bundle_config({"frontend": "s3prl"}, "config.yaml")


def test_checks_apply_inside_an_untrusted_bundle_only(tmp_path):
    (tmp_path / "config.yaml").write_text("frontend: default\n")
    with untrusted_bundle(tmp_path):
        check_bundle_file(tmp_path / "config.yaml")
        with pytest.raises(UntrustedBundleError, match="outside the bundle"):
            check_bundle_file(tmp_path.parent / "config.yaml")
        with pytest.raises(UntrustedBundleError, match="s3prl"):
            check_bundle_config({"frontend": "s3prl"}, "config.yaml")
    check_bundle_file(tmp_path.parent / "config.yaml")


def test_refused_components_finds_nested_values_case_insensitively():
    config = {"frontend": "fused", "frontend_conf": {"frontends": [{"t": "S3PRL"}]}}
    assert refused_components(config) == ["S3PRL"]
    assert refused_components({"frontend": "default"}) == []


def test_check_bundle_file_resolves_symlinks_before_parent_parts(tmp_path):
    """``link/../x`` opens ``x`` next to the link target, not next to the link."""
    root = tmp_path / "bundle"
    (tmp_path / "outside" / "sub").mkdir(parents=True)
    (tmp_path / "outside" / "config.yaml").write_text("frontend: s3prl\n")
    (root / "sub").mkdir(parents=True)
    (root / "config.yaml").write_text("frontend: default\n")
    (root / "link").symlink_to(tmp_path / "outside" / "sub")
    with untrusted_bundle(root):
        with pytest.raises(UntrustedBundleError, match="outside the bundle"):
            check_bundle_file(root / "link" / ".." / "config.yaml")
        checked = check_bundle_file(root / "sub" / ".." / "config.yaml")
    assert checked.read_text() == "frontend: default\n"


def test_check_bundle_file_returns_the_blob_a_snapshot_file_links_to(tmp_path):
    repo = tmp_path / "models--org--name"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").write_text("frontend: default\n")
    root = repo / "snapshots" / "rev"
    root.mkdir(parents=True)
    (root / "config.yaml").symlink_to(repo / "blobs" / "abc")
    with untrusted_bundle(root):
        assert check_bundle_file(root / "config.yaml") == (repo / "blobs" / "abc")
        # A path that is not itself a snapshot link may not reach the blobs.
        with pytest.raises(UntrustedBundleError, match="outside the bundle"):
            check_bundle_file(root / ".." / ".." / "blobs" / "abc")


def test_check_bundle_file_returns_the_blob_in_the_shared_store(tmp_path):
    """huggingface_hub 2 links a large blob on to ``hub/blobs/<xx>/<sha>``."""
    hub = tmp_path / "hub"
    repo = hub / "models--org--name"
    (hub / "blobs" / "73").mkdir(parents=True)
    (hub / "blobs" / "73" / "7358a2").write_bytes(b"w")
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "34822f").symlink_to(hub / "blobs" / "73" / "7358a2")
    root = repo / "snapshots" / "rev"
    root.mkdir(parents=True)
    (root / "model.pth").symlink_to(repo / "blobs" / "34822f")
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "model.pth").write_bytes(b"w")
    (root / "other.pth").symlink_to(tmp_path / "blobs" / "model.pth")
    with untrusted_bundle(root):
        checked = check_bundle_file(root / "model.pth")
        assert checked == hub / "blobs" / "73" / "7358a2"
        # A blobs/ directory that is not the cache's is still outside.
        with pytest.raises(UntrustedBundleError, match="outside the bundle"):
            check_bundle_file(root / "other.pth")


# The download goes to tmp_path, so the CI Hugging Face cache never serves it
# and every run fetches the 33 MB checkpoint from the Hub. The 10 s default
# timed out on master (ubuntu and debian12, 2026-12-15).
@pytest.mark.execution_timeout(60)
def test_check_bundle_file_accepts_a_real_hub_snapshot(tmp_path):
    """Check files laid out by the installed huggingface_hub, not by hand.

    The layouts above follow one huggingface_hub version each; this snapshot
    is whatever the installed version writes (with 2.x, weights in a store
    shared across the cache).
    """
    from huggingface_hub import snapshot_download

    names = (
        "exp/asr_train_raw_bpe/config.yaml",
        "exp/asr_train_raw_bpe/1epoch.pth",
    )
    # Download only the files checked below; the repository also holds a
    # 27 MB LM checkpoint this test does not read.
    root = Path(
        snapshot_download(
            "espnet/kamo-naoyuki-mini_an4_asr_train_raw_bpe_valid.acc.best",
            cache_dir=tmp_path,
            allow_patterns=list(names),
        )
    )
    with untrusted_bundle(root):
        for name in names:
            assert Path(check_bundle_file(root / name)).is_file(), name


def test_refused_components_terminates_on_a_self_referencing_config():
    config = yaml.safe_load("a: &a\n  frontend: s3prl\n  self: *a\nb: &b [*b]\n")
    assert refused_components(config) == ["s3prl"]


# Tasks whose registries the allowed ESPnet2 inference backends build from
# (espnet3.utils.untrusted_targets.UNTRUSTED_ALLOWED_TARGETS), plus SSLTask,
# which the espnet_ssl frontend builds from.
TASKS_OF_ALLOWED_BACKENDS = (
    "espnet2.tasks.asr.ASRTask",
    "espnet2.tasks.asr_transducer.ASRTransducerTask",
    "espnet2.tasks.s2t.S2TTask",
    "espnet2.tasks.s2t_ctc.S2TTask",
    "espnet2.tasks.cls.CLSTask",
    "espnet2.tasks.gan_codec.GANCodecTask",
    "espnet2.tasks.lm.LMTask",
    "espnet2.tasks.enh_s2t.EnhS2TTask",
    "espnet2.tasks.ssl.SSLTask",
)


def _s3prl_names_not_refused(tasks):
    """Return registry names that build S3prlFrontend but are not refused."""
    from espnet2.asr.frontend.s3prl import S3prlFrontend

    missed = []
    for task in tasks:
        for choices in task.class_choices_list:
            for name, cls in choices.classes.items():
                if (
                    isinstance(cls, type)
                    and issubclass(cls, S3prlFrontend)
                    and name.lower() not in REFUSED_COMPONENTS
                ):
                    missed.append(f"{task.__module__}.{choices.name}: {name}")
    return missed


def _tasks():
    from hydra.utils import get_class

    return [get_class(path) for path in TASKS_OF_ALLOWED_BACKENDS]


def test_every_registry_name_for_s3prl_is_refused():
    """A new registry name for S3prlFrontend must be added to the refusal."""
    from espnet2.asr.frontend.s3prl import S3prlFrontend

    tasks = _tasks()
    # The check is not vacuous: the ASR registry does build S3PRL.
    assert any(
        cls is S3prlFrontend
        for task in tasks
        for choices in task.class_choices_list
        for cls in choices.classes.values()
    )
    assert _s3prl_names_not_refused(tasks) == []


def test_an_s3prl_alias_in_a_registry_is_reported(monkeypatch):
    from espnet2.asr.frontend.s3prl import S3prlFrontend
    from espnet2.tasks.asr import ASRTask, frontend_choices

    monkeypatch.setitem(frontend_choices.classes, "wavlm", S3prlFrontend)
    assert _s3prl_names_not_refused([ASRTask]) == ["espnet2.tasks.asr.frontend: wavlm"]


def test_fused_frontend_builds_s3prl_only_under_the_refused_name():
    """FusedFrontends picks a frontend by comparing frontend_type to literals."""
    import ast
    import inspect

    from espnet2.asr.frontend import fused

    literals = {
        node.comparators[0].value
        for node in ast.walk(ast.parse(inspect.getsource(fused)))
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "frontend_type"
        and isinstance(node.comparators[0], ast.Constant)
    }
    # Any other name added here must be checked and, if it builds S3PRL,
    # added to REFUSED_COMPONENTS.
    assert literals == {"default", "s3prl"}
