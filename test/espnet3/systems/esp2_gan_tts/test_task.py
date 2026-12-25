"""Tests for the ESPnet3 GAN-TTS task compatibility copy."""

import io

import pytest
import yaml

from espnet2.tasks.gan_tts import GANTTSTask as ESPnet2GANTTSTask
from espnet3.systems.esp2_gan_tts.task import GANTTSTask, tts_choices


def test_add_arguments():
    """Ensure parser construction succeeds."""
    GANTTSTask.get_parser()


def test_add_arguments_help(capsys):
    """The parser's ``--help`` prints the task's options and exits with status 0."""
    parser = GANTTSTask.get_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])

    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("usage:")
    assert "--tts_conf" in captured.out


def test_main_help(capsys):
    """``main --help`` prints the same help and exits with status 0."""
    with pytest.raises(SystemExit) as excinfo:
        GANTTSTask.main(cmd=["--help"])

    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage:")
    assert "--tts_conf" in out


def test_main_print_config(monkeypatch):
    """``main --print_config`` prints the default config as YAML and exits with 0."""
    # ``print_config`` bound ``sys.stdout`` as its default when espnet2 was
    # imported, out of reach of ``capsys``, so hand it a buffer instead.
    printed = io.StringIO()
    print_config = GANTTSTask.print_config
    monkeypatch.setattr(GANTTSTask, "print_config", lambda: print_config(printed))

    with pytest.raises(SystemExit) as excinfo:
        GANTTSTask.main(cmd=["--print_config"])

    assert excinfo.value.code == 0
    config = yaml.safe_load(printed.getvalue())
    assert config["tts"] == tts_choices.default
    # The chosen model's own defaults are filled in.
    assert config["tts_conf"]["cache_generator_outputs"] is True
    # Options that only make sense on a command line are left out.
    assert "print_config" not in config
    assert "config" not in config
    # The copy prints what espnet2's task prints.
    espnet2_printed = io.StringIO()
    ESPnet2GANTTSTask.print_config(espnet2_printed)
    assert config == yaml.safe_load(espnet2_printed.getvalue())


def test_main_with_no_args(capsys):
    """``main`` without the required arguments is a usage error, status 2."""
    with pytest.raises(SystemExit) as excinfo:
        GANTTSTask.main(cmd=[])

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "the following arguments are required: --output_dir" in captured.err


def test_main_rejects_unknown_argument(capsys):
    """An option the task does not define is a usage error, status 2."""
    with pytest.raises(SystemExit) as excinfo:
        GANTTSTask.main(cmd=["--no_such_option"])

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --no_such_option" in capsys.readouterr().err


def test_print_config_and_load_it(tmp_path):
    """Ensure printed config can be parsed back."""
    config_file = tmp_path / "config.yaml"
    with config_file.open("w") as f:
        GANTTSTask.print_config(f)
    parser = GANTTSTask.get_parser()
    parser.parse_args(["--config", str(config_file)])


@pytest.mark.parametrize("inference", [True, False])
def test_data_names_match_espnet2(inference):
    """The copy must keep espnet2's required/optional data field names."""
    assert GANTTSTask.required_data_names(
        True, inference
    ) == ESPnet2GANTTSTask.required_data_names(True, inference)
    assert GANTTSTask.optional_data_names(
        True, inference
    ) == ESPnet2GANTTSTask.optional_data_names(True, inference)
    if not inference:
        assert "spembs" in GANTTSTask.optional_data_names(True, inference)
