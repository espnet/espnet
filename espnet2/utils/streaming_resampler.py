"""Time-aligned polyphase resampling for mono audio streams."""

from math import gcd

import numpy as np
from scipy.signal import firwin, upfirdn


class _PhaseTable:
    """Interpolate a windowed sinc at the rational clock's fractional input position."""

    phases = 256

    def __init__(self, up, down):
        radius = 32 * max(up, down) / up
        self.width = int(np.ceil(radius))
        offsets = np.arange(-self.width, self.width + 1)
        distance = offsets - np.arange(self.phases + 1)[:, None] / self.phases
        cutoff = 0.96 * min(1.0, up / down)
        window = np.i0(8.0 * np.sqrt(np.maximum(0, 1 - (distance / radius) ** 2)))
        taps = cutoff * np.sinc(cutoff * distance) * window / np.i0(8.0)
        taps[np.abs(distance) > radius] = 0
        taps /= taps[:-1].sum(axis=1).mean()
        self.taps = taps.astype(np.float32)

    def apply(self, buffer, input_start, start, end, up, down):
        padded = np.pad(buffer, self.width)
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * self.width + 1)
        output = np.empty(end - start, dtype=np.float32)
        # Bound the temporary sample and coefficient arrays for whole-file inputs.
        batch_size = max(1, 262144 // windows.shape[1])
        for first in range(start, end, batch_size):
            stop = min(first + batch_size, end)
            centres, remainder = np.divmod(
                np.arange(first, stop, dtype=np.int64) * down, up
            )
            phase, fraction = np.divmod(remainder * self.phases, up)
            samples = windows[centres - input_start]
            left = np.einsum("ij,ij->i", samples, self.taps[phase])
            right = np.einsum("ij,ij->i", samples, self.taps[phase + 1])
            output[first - start : stop - start] = left + (right - left) * (
                fraction / up
            )
        return output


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
        self.phase_table = None
        if self.up > 1024:
            # Nearby rates such as 48001 -> 16000 have thousands of distinct phases.
            self.phase_table = _PhaseTable(self.up, self.down)
            # Both neighbouring phases must see the same window across chunk boundaries.
            self.half_length = self.phase_table.width * self.up
        else:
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

        first_needed = max(0, (output_end * self.down - self.half_length) // self.up)
        if self.phase_table is None:
            filtered = upfirdn(self.taps, self.buffer, up=self.up, down=self.down)
            offset = self.centre - self.input_start * self.up // self.down
            output = filtered[offset + self.output_count : offset + output_end].copy()
            # upfirdn starts each block at phase zero.
            keep_from = first_needed // self.down * self.down
        else:
            output = self.phase_table.apply(
                self.buffer,
                self.input_start,
                self.output_count,
                output_end,
                self.up,
                self.down,
            )
            keep_from = first_needed
        self.output_count = output_end
        self.buffer = self.buffer[keep_from - self.input_start :].copy()
        self.input_start = keep_from
        return output
