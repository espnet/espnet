import ast
import importlib.util
from pathlib import Path

DOC_SCRIPT = Path(__file__).resolve().parents[2] / "doc" / "generate_code_doc.py"
_SPEC = importlib.util.spec_from_file_location("generate_code_doc", DOC_SCRIPT)
generate_code_doc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(generate_code_doc)


def test_parse_ruff_input_concise_and_alias():
    lines = [
        "./sample_module.py:1:1: D100 Missing docstring in public module\n",
        "pkg/mod.py:27:5: D102 Missing docstring in public method\n",
        (
            "espnet3/example.py:1:5: undocumented-public-function: "
            "Missing docstring in public function\n"
        ),
        "pkg/mod.py:40:1: F401 unused import\n",
    ]
    parsed = list(generate_code_doc.parse_ruff_input(lines))
    assert parsed == [
        {"file_path": "./sample_module.py", "line": 1, "col": "1", "error": "D100"},
        {"file_path": "pkg/mod.py", "line": 27, "col": "5", "error": "D102"},
        {"file_path": "espnet3/example.py", "line": 1, "col": "5", "error": "D103"},
    ]
    assert list(generate_code_doc.parse_flake8_input(lines)) == parsed


def test_parse_ruff_input_full_and_preview():
    lines = [
        "D101 Missing docstring in public class\n",
        " --> pkg/a.py:10:7\n",
        "\n",
        "undocumented-public-function: Missing docstring in public function\n",
        " --> pkg/b.py:22:5\n",
        "  |\n",
        "22 | def f():\n",
        "  |\n",
        "F401 `os` imported but unused\n",
        " --> pkg/b.py:1:8\n",
    ]
    parsed = list(generate_code_doc.parse_ruff_input(lines))
    assert parsed == [
        {"file_path": "pkg/a.py", "line": 10, "col": "7", "error": "D101"},
        {"file_path": "pkg/b.py", "line": 22, "col": "5", "error": "D103"},
    ]


def test_parse_ruff_input_empty_and_unrelated():
    assert list(generate_code_doc.parse_ruff_input([])) == []
    assert (
        list(
            generate_code_doc.parse_ruff_input(
                ["pkg/x.py:3:1: D205 1 blank line required\n", "Found 1 error.\n"]
            )
        )
        == []
    )


def test_find_element_at_line_normal_and_abnormal(tmp_path):
    src = tmp_path / "sample.py"
    src.write_text("class Foo:\n    pass\n\ndef bar():\n    return 1\n")

    cls_res = generate_code_doc.find_element_at_line(str(src), 1)
    assert isinstance(cls_res["node"], ast.ClassDef)
    assert cls_res["node"].name == "Foo"

    fn_res = generate_code_doc.find_element_at_line(str(src), 4)
    assert isinstance(fn_res["node"], ast.FunctionDef)
    assert fn_res["node"].name == "bar"

    assert generate_code_doc.find_element_at_line(str(src), 99) is None
    assert generate_code_doc.find_element_at_line(str(tmp_path / "missing.py"), 1) is (
        None
    )

    bad = tmp_path / "bad.py"
    bad.write_text("def broken(:\n")
    assert generate_code_doc.find_element_at_line(str(bad), 1) is None
