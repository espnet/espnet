from typing import Collection, Optional

from typeguard import typechecked

# One try per package: bundled, a missing jaconv - Japanese - disables the
# tacotron cleaner - English - and vice versa.
try:
    import tacotron_cleaner.cleaners as tacotron_cleaners
except ImportError:
    tacotron_cleaners = None

try:
    from jaconv import jaconv
except ImportError:
    jaconv = None

# We removed underthesea from tts extra requirement because it
# causes installation issues with pyproject.toml (See #6239 for details).
try:
    from vietnamese_cleaner import vietnamese_cleaners
except ImportError:
    vietnamese_cleaners = None

from espnet2.text.korean_cleaner import KoreanCleaner

try:
    from whisper.normalizers import BasicTextNormalizer, EnglishTextNormalizer
except (ImportError, SyntaxError):
    BasicTextNormalizer = None
    EnglishTextNormalizer = None


class TextCleaner:
    """Text cleaner.

    Examples:
        >>> cleaner = TextCleaner("tacotron")
        >>> cleaner("(Hello-World);   &  jr. & dr.")
        'HELLO WORLD, AND JUNIOR AND DOCTOR'

    """

    @typechecked
    def __init__(self, cleaner_types: Optional[Collection[str]] = None):

        if cleaner_types is None:
            self.cleaner_types = []
        elif isinstance(cleaner_types, str):
            self.cleaner_types = [cleaner_types]
        else:
            self.cleaner_types = list(cleaner_types)

        self.whisper_cleaners = {}
        self.whisper_cleaner = None
        for t in self.cleaner_types:
            if t == "whisper_en" and EnglishTextNormalizer is not None:
                if t not in self.whisper_cleaners:
                    self.whisper_cleaners[t] = EnglishTextNormalizer()
                self.whisper_cleaner = self.whisper_cleaners[t]
            elif t == "whisper_basic" and BasicTextNormalizer is not None:
                if t not in self.whisper_cleaners:
                    self.whisper_cleaners[t] = BasicTextNormalizer()
                self.whisper_cleaner = self.whisper_cleaners[t]

    def __call__(self, text: str) -> str:
        for t in self.cleaner_types:
            if t == "tacotron":
                if tacotron_cleaners is None:
                    raise RuntimeError(
                        "tacotron_cleaner is not installed: pip install espnet[tts]"
                    )
                text = tacotron_cleaners.custom_english_cleaners(text)
            elif t == "jaconv":
                if jaconv is None:
                    raise RuntimeError(
                        "jaconv is not installed: pip install espnet[tts]"
                    )
                text = jaconv.normalize(text)
            elif t == "vietnamese":
                if vietnamese_cleaners is None:
                    raise RuntimeError(
                        "Please install underthesea" "by `pip install underthesea`"
                    )
                text = vietnamese_cleaners.vietnamese_cleaner(text)
            elif t == "korean_cleaner":
                text = KoreanCleaner.normalize_text(text)
            elif t in ("whisper_en", "whisper_basic"):
                if t not in self.whisper_cleaners:
                    raise RuntimeError(
                        "whisper is not installed: pip install openai-whisper"
                    )
                text = self.whisper_cleaners[t](text)
            else:
                raise RuntimeError(f"Not supported: type={t}")

        return text
