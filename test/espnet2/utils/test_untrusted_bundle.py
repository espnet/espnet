"""Tests for the checks applied while an untrusted bundle is built."""

import pytest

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
