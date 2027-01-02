"""The ``create_token_list`` stage: build a token list from the training text.

``ESP2GANSVSSystem.create_token_list`` is a thin method that calls
:func:`create_token_list` with the training config. The stage reads the
training text from the recipe's ``text_builder``. A copy of
``espnet3.systems.f5tts.src.create_token_list``, kept in this system so that
it does not depend on another system; ``text_builder`` replaces F5-TTS's
manifest and ``vocab_builder`` inputs.
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Iterator

from hydra.utils import instantiate
from omegaconf import DictConfig

from espnet2.text.build_tokenizer import build_tokenizer
from espnet2.text.cleaner import TextCleaner
from espnet3.systems.base.system import BaseSystem

logger = logging.getLogger(__name__)


def _iter_training_texts(text_builder_config: DictConfig) -> Iterator[str]:
    """Yield the non-empty training transcripts that ``text_builder`` returns.

    Raises:
        RuntimeError: If ``text_builder`` returns something that is not an
            iterable of strings.
    """
    texts = instantiate(text_builder_config, _convert_="all")
    if isinstance(texts, (str, bytes)) or not hasattr(texts, "__iter__"):
        raise RuntimeError(
            "training_config.create_token_list.text_builder must return an "
            f"iterable of transcripts, got {type(texts).__name__}."
        )
    for text in texts:
        if not isinstance(text, str):
            raise RuntimeError(
                "training_config.create_token_list.text_builder must return "
                f"strings, got {type(text).__name__}."
            )
        if text.strip():
            yield text


def create_token_list(config: DictConfig) -> None:
    """Write the token list of the training transcripts to a file.

    The body of the ``create_token_list`` stage. It reads the training
    transcripts from ``text_builder``, cleans and tokenizes them with
    ESPnet2's text front end, and writes one token per line to
    ``save_path/filename``, most frequent first with the configured special
    symbols inserted.

    Configuration should include (under ``create_token_list``):

      - ``save_path``: Directory in which to save the token-list file.
      - ``filename``: Token-list file name, such as ``tokens.txt``.
      - ``text_builder``: Hydra config whose ``_target_`` returns the
        training transcripts; every other key is passed to it as a keyword
        argument. Empty transcripts are skipped.
      - ``token_type``: ``char``, ``word``, ``bpe`` or ``phn``. Defaults to
        ``char``.
      - ``cleaner``: Optional text-cleaner name, such as ``tacotron``.
      - ``g2p``: Optional grapheme-to-phoneme model name.
      - ``bpemodel``, ``delimiter``, ``space_symbol``,
        ``non_linguistic_symbols``, ``remove_non_linguistic_symbols``:
        Forwarded to ``espnet2.text.build_tokenizer.build_tokenizer``.
      - ``add_symbol`` / ``add_nonsplit_symbol``: Special symbols to insert,
        each written ``"<symbol>:<index>"``; a negative index counts from
        the end.
      - ``cutoff``: Drop tokens seen this many times or fewer. Defaults to
        ``0``, which keeps every token.
      - ``vocabulary_size``: Upper bound on the list length, special symbols
        included. ``0`` or a negative value means unlimited.

    Args:
        config: Training config holding the ``create_token_list`` block.

    Raises:
        RuntimeError: If the ``create_token_list`` block, ``save_path``,
            ``filename`` or ``text_builder`` is missing, ``text_builder``
            returns anything but strings, ``vocabulary_size`` is smaller than
            the number of ``add_symbol`` entries, or a special symbol is not
            written ``"<symbol>:<index>"``.

    Example:
        .. code-block:: yaml

            create_token_list:
              save_path: ${data_dir}/token_list/phn_none
              filename: tokens.txt
              text_builder:
                _target_: egs3.acesinger.esp2_gan_svs.dataset.gather_training_text
              token_type: phn
              add_symbol:
                - "<blank>:0"
                - "<unk>:1"
                - "<sos/eos>:-1"

        With a ``text_builder`` whose only transcript is ``a b a``:

        .. code-block:: python

            >>> create_token_list(training_config)
            >>> Path("data/token_list/phn_none/tokens.txt").read_text().split()
            ['<blank>', '<unk>', 'a', 'b', '<sos/eos>']

    Note:
        Running the stage again overwrites the token list. Tokens seen
        equally often keep the order in which they first appear.
    """
    create_token_list_config = BaseSystem._get_required_config(
        config,
        "create_token_list",
        "training_config.create_token_list must be set for create_token_list stage.",
    )
    save_dir = Path(
        BaseSystem._get_required_config(
            create_token_list_config,
            "save_path",
            "training_config.create_token_list.save_path must be set "
            "for create_token_list stage.",
        )
    )
    filename = BaseSystem._get_required_config(
        create_token_list_config,
        "filename",
        "training_config.create_token_list.filename must be set "
        "(e.g. 'tokens.txt'); save_path is the output directory.",
    )
    text_builder_config = BaseSystem._get_required_config(
        create_token_list_config,
        "text_builder",
        "training_config.create_token_list.text_builder must be set to return "
        "the training transcripts.",
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / filename

    text_cleaner = TextCleaner(create_token_list_config.get("cleaner", None))

    # Defaults match espnet2's tokenizer front end where applicable.
    add_symbol = create_token_list_config.get("add_symbol", [])
    add_nonsplit_symbol = create_token_list_config.get("add_nonsplit_symbol", [])
    cutoff = create_token_list_config.get("cutoff", 0)
    vocabulary_size = create_token_list_config.get("vocabulary_size", 0)

    tokenizer = build_tokenizer(
        token_type=create_token_list_config.get("token_type", "char"),
        bpemodel=create_token_list_config.get("bpemodel", None),
        delimiter=create_token_list_config.get("delimiter", None),
        space_symbol=create_token_list_config.get("space_symbol", "<space>"),
        non_linguistic_symbols=create_token_list_config.get(
            "non_linguistic_symbols", None
        ),
        remove_non_linguistic_symbols=create_token_list_config.get(
            "remove_non_linguistic_symbols", False
        ),
        g2p_type=create_token_list_config.get("g2p", None),
        nonsplit_symbol=add_nonsplit_symbol,
    )

    counter = Counter()
    for text in _iter_training_texts(text_builder_config):
        counter.update(tokenizer.text2tokens(text_cleaner(text)))

    # Most frequent first, dropping tokens at or below the cutoff.
    tokens_and_counts = [
        (token, count) for token, count in counter.most_common() if count > cutoff
    ]

    # Restrict the vocabulary size
    if vocabulary_size > 0:
        if vocabulary_size < len(add_symbol):
            raise RuntimeError(f"vocabulary_size is too small: {vocabulary_size}")
        tokens_and_counts = tokens_and_counts[: vocabulary_size - len(add_symbol)]

    for symbol_and_id in add_symbol + add_nonsplit_symbol:
        # e.g symbol="<blank>:0"
        try:
            symbol, idx = symbol_and_id.split(":")
            idx = int(idx)
        except ValueError:
            raise RuntimeError(f"Format error: e.g. '<blank>:0': {symbol_and_id}")
        symbol = symbol.strip()

        # e.g. idx=0  -> append as the first symbol
        # e.g. idx=-1 -> append as the last symbol
        if idx < 0:
            idx = len(tokens_and_counts) + 1 + idx
        tokens_and_counts.insert(idx, (symbol, None))

    with open(output_path, "w", encoding="utf-8") as output_file:
        for token, _ in tokens_and_counts:
            output_file.write(f"{token}\n")

    total_count = sum(counter.values())
    in_vocabulary_count = sum(
        count for _, count in tokens_and_counts if count is not None
    )
    if total_count > 0:
        logger.info(
            "OOV rate = %.2f %%",
            (total_count - in_vocabulary_count) / total_count * 100,
        )
    else:
        logger.warning("create_token_list: the training text contained no tokens.")
