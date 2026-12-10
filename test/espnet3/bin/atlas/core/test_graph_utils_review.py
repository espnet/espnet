"""Regression coverage for graph validation and config serialization."""

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import AtlasError
from espnet3.bin.atlas.core.utils import save_yaml, split_patch_by_search_space


def test_graph_routes_allow_forward_reference_and_reject_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "espnet3.bin.atlas.core.graph.load_stage_class", lambda *a, **k: None
    )
    path = tmp_path / "graph.yaml"
    path.write_text(
        "start: first\nnodes:\n  first:\n    target: a.B\n"
        "    'on':\n      success: second\n  second:\n    target: a.B\n"
    )
    assert load_graph(path).route("first", "success") == "second"
    path.write_text(path.read_text().replace("success: second", "success: missing"))
    with pytest.raises(AtlasError, match="undefined node 'missing'"):
        load_graph(path)


def test_invalid_node_type_reports_error(tmp_path):
    path = tmp_path / "graph.yaml"
    path.write_text("start: first\nnodes:\n  first: invalid\n")
    with pytest.raises(AtlasError, match="Node 'first' must be a mapping"):
        load_graph(path)


def test_save_yaml_respects_resolve(tmp_path):
    cfg = OmegaConf.create({"a": 1, "b": "${a}"})
    path = tmp_path / "config.yaml"
    save_yaml(path, cfg, resolve=False)
    assert "${a}" in path.read_text()
    save_yaml(path, cfg, resolve=True)
    assert "${a}" not in path.read_text()


def test_search_space_mapping_rules():
    patch = {"optimizer.lr": 1, "trainer.max_epochs": 2}
    kept, removed = split_patch_by_search_space(
        patch, {"allowed_keys": ["optimizer.*"]}
    )
    assert kept == {"optimizer.lr": 1}
    assert removed == ["trainer.max_epochs"]
