import argparse

import pytest

from espnet2.tasks.enh_s2t import EnhS2TTask


def test_add_arguments():
    EnhS2TTask.get_parser()


def test_add_arguments_help():
    parser = EnhS2TTask.get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])


def test_main_help():
    with pytest.raises(SystemExit):
        EnhS2TTask.main(cmd=["--help"])


def test_main_print_config():
    with pytest.raises(SystemExit):
        EnhS2TTask.main(cmd=["--print_config"])


def test_main_with_no_args():
    with pytest.raises(SystemExit):
        EnhS2TTask.main(cmd=[])


def test_print_config_and_load_it(tmp_path):
    config_file = tmp_path / "config.yaml"
    with config_file.open("w") as f:
        EnhS2TTask.print_config(f)
    parser = EnhS2TTask.get_parser()
    parser.parse_args(["--config", str(config_file)])


def test_build_model_does_not_run_subtask_series(tmp_path):
    """A model's config.yaml sets subtask_series, so its entries are only names."""
    marker = tmp_path / "marker"
    entry = f"x_model_conf if open({str(marker)!r}, 'w') else args.enh"
    args = argparse.Namespace(subtask_series=[entry], model_conf={})

    with pytest.raises(ValueError, match="subtask_series may only contain"):
        EnhS2TTask.build_model(args)
    assert not marker.exists()
