"""Read the audio sample rate a model was trained on from its config."""

from typing import Any, Optional, Union

import humanfriendly


def parse_sample_rate(rate: Union[int, float, str]) -> int:
    """Return a sample rate in Hz, given as a number or a string like "16k"."""
    return humanfriendly.parse_size(rate) if isinstance(rate, str) else int(rate)


def frontend_sample_rate(train_args: Any) -> Optional[int]:
    """Return `frontend_conf.fs` in Hz, or None if the config does not set it."""
    frontend = getattr(train_args, "frontend_conf", None) or {}
    rate = frontend.get("fs")
    return parse_sample_rate(rate) if rate else None
