"""Time-aligned polyphase resampling for mono audio streams."""

from math import gcd

import numpy as np
from scipy.signal import firwin, upfirdn


class StreamingResampler:
    """Release samples as soon as the centred anti-aliasing filter can compute them."""

    def __init__(self, input_rate: int, output_rate: int):
        if input_rate <= 0 or output_rate <= 0:
            raise ValueError("Sample rates must be positive")
        factor = gcd(input_rate, output_rate)
        self.up = output_rate // factor
        self.down = input_rate // factor
        # Leave room for the anti-aliasing transition below the lower Nyquist rate.
        rate = max(self.up, self.down)
        self.half_length = 32 * rate if rate > 1 else 0
        taps = (
            firwin(2 * self.half_length + 1, 0.96 / rate, window=("kaiser", 8.0))
            if rate > 1
            else np.ones(1)
        )
        # Centre the filter on an output sample so the output starts at time zero.
        padding = -self.half_length % self.down
        self.taps = np.pad(taps.astype(np.float32) * self.up, (padding, 0))
        self.centre = (self.half_length + padding) // self.down
        self.delay_s = self.half_length / (self.up * input_rate)
        self.buffer = np.empty(0, dtype=np.float32)
        self.input_start = 0
        self.output_count = 0

    def resample_chunk(self, chunk: np.ndarray, *, last: bool = False) -> np.ndarray:
        """Resample a chunk, zero-padding the right edge when last=True."""
        self.buffer = np.concatenate((self.buffer, np.asarray(chunk, dtype=np.float32)))
        input_end = self.input_start + len(self.buffer)
        # Output j needs input through floor((j * down + half_length) / up).
        limit = input_end * self.up - (0 if last else self.half_length)
        output_end = (limit + self.down - 1) // self.down
        if output_end <= self.output_count:
            return np.empty(0, dtype=np.float32)

        filtered = upfirdn(self.taps, self.buffer, up=self.up, down=self.down)
        offset = self.centre - self.input_start * self.up // self.down
        output = filtered[offset + self.output_count : offset + output_end].copy()
        self.output_count = output_end
        # Keep the filter history and start the next block on the same rational phase.
        first_needed = max(0, (output_end * self.down - self.half_length) // self.up)
        keep_from = first_needed // self.down * self.down
        self.buffer = self.buffer[keep_from - self.input_start :].copy()
        self.input_start = keep_from
        return output
