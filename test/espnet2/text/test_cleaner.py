import pytest

import espnet2.text.cleaner as cleaner_module
from espnet2.text.cleaner import TextCleaner


@pytest.fixture(params=["tacotron", "jaconv"])
def cleaner(request):
    return TextCleaner(request.param)


def test_repr(cleaner):
    print(cleaner)


def test_call(cleaner):
    if cleaner.cleaner_types[0] == "tacotron":
        assert (
            cleaner("(Hello-World);   &  jr. & dr.")
            == "HELLO WORLD, AND JUNIOR AND DOCTOR"
        )
    elif cleaner.cleaner_types[0] == "jaconv":
        assert cleaner("ティロ･フィナ〜レ") == "ティロ・フィナーレ"


def _stub_whisper_normalizers(monkeypatch):
    init_calls = []

    class FakeEnglishNormalizer:
        def __init__(self):
            init_calls.append("en")

        def __call__(self, text):
            return f"{text}->en"

    class FakeBasicNormalizer:
        def __init__(self):
            init_calls.append("basic")

        def __call__(self, text):
            return f"{text}->basic"

    monkeypatch.setattr(cleaner_module, "EnglishTextNormalizer", FakeEnglishNormalizer)
    monkeypatch.setattr(cleaner_module, "BasicTextNormalizer", FakeBasicNormalizer)
    return init_calls


def test_whisper_en_and_basic_both_applied(monkeypatch):
    _stub_whisper_normalizers(monkeypatch)
    assert TextCleaner(["whisper_en", "whisper_basic"])("x") == "x->en->basic"
    assert TextCleaner(["whisper_basic", "whisper_en"])("x") == "x->basic->en"


def test_unknown_whisper_cleaner_raises(monkeypatch):
    _stub_whisper_normalizers(monkeypatch)
    cleaner = TextCleaner(["whisper_en", "whisper_unknown"])
    with pytest.raises(RuntimeError, match="Not supported: type=whisper_unknown"):
        cleaner("x")


@pytest.mark.parametrize("cleaner_type", ["whisper_en", "whisper_basic"])
def test_missing_whisper_raises_install_error(monkeypatch, cleaner_type):
    monkeypatch.setattr(cleaner_module, "BasicTextNormalizer", None)
    monkeypatch.setattr(cleaner_module, "EnglishTextNormalizer", None)
    cleaner = TextCleaner(cleaner_type)
    with pytest.raises(RuntimeError, match="openai-whisper"):
        cleaner("x")


@pytest.mark.parametrize(
    "cleaner_type, tag",
    [("whisper_en", "en"), ("whisper_basic", "basic")],
)
def test_whisper_duplicate_type_reuses_instance(monkeypatch, cleaner_type, tag):
    init_calls = _stub_whisper_normalizers(monkeypatch)
    cleaner = TextCleaner([cleaner_type, cleaner_type])
    assert init_calls == [tag]
    assert cleaner("x") == f"x->{tag}->{tag}"
