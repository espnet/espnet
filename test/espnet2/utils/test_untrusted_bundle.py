"""Tests for the checks applied while an untrusted bundle is built."""

import pytest
import yaml

from espnet2.utils.untrusted_bundle import (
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


def test_refused_components_terminates_on_a_self_referencing_config():
    config = yaml.safe_load("a: &a\n  frontend: s3prl\n  self: *a\nb: &b [*b]\n")
    assert refused_components(config) == ["s3prl"]
