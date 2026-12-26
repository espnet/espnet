"""VERSA metric that scores a test set with several VERSA processes."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import List, Sequence

from espnet3.components.metrics.versa import _VERSA_FAILURE_MARKERS, VersaMetric

logger = logging.getLogger(__name__)


def _find_option_value_index(cmd: List[str], option: str) -> int:
    """Return the index of the value of ``option`` in the scorer command."""
    return cmd.index(option) + 1


class ShardedVersaMetric(VersaMetric):
    """Shared :class:`VersaMetric` that splits the scoring over ``nj`` processes.

    The SVS metrics are slow: ``mcd_f0`` with DTW takes about five seconds
    per utterance at 44.1 kHz, so a single VERSA process needs hours for a
    test set of a few thousand utterances. VERSA's own ``--num_workers`` is
    CPU-only, and with SingMOS loaded it hangs. As in
    ``egs2/TEMPLATE/svs1/svs.sh``, the utterances are instead split into
    ``nj`` shards, each scored by its own ``versa.bin.scorer`` process
    (``--rank`` picks its GPU), and the per-utterance records are joined
    into the one result file the shared metric aggregates. The first
    utterance is scored alone before the shards start, so the models are
    downloaded once rather than by every process at the same time. Everything
    else, the declared inputs and outputs, ``update``/``compute``, the
    averages and the check that every configured metric produced a score, is
    the shared metric's. Each shard's output goes to ``versa.<shard>.log``
    next to the result file.

    Example:
        An entry of ``metrics`` in a recipe's ``conf/metrics.yaml``:

        .. code-block:: yaml

            - metric:
                _target_: espnet3.systems.esp2_gan_svs.metrics.versa.ShardedVersaMetric
                score_config:
                  - name: mcd_f0
                    f0min: 40
                    f0max: 800
                    dtw: true
                outputs: [mcd, f0rmse, f0corr]
                nj: 32
              inputs:
                wav: wav
                ref: dataset:singing
    """

    def __init__(
        self,
        score_config,
        outputs: Sequence[str],
        wav_key: str = "wav",
        ref_key: str = "ref",
        text_key: str | None = None,
        use_gpu: bool = True,
        io: str = "soundfile",
        nj: int = 1,
    ) -> None:
        """Store the shared metric's settings and the number of processes.

        Args:
            score_config: As in :class:`VersaMetric`.
            outputs: As in :class:`VersaMetric`.
            wav_key: As in :class:`VersaMetric`.
            ref_key: As in :class:`VersaMetric`.
            text_key: As in :class:`VersaMetric`.
            use_gpu: As in :class:`VersaMetric`. Shard ``i`` runs on GPU
                ``i % <number of GPUs>``.
            io: As in :class:`VersaMetric`.
            nj: Number of VERSA processes. ``1`` runs the shared metric's
                single process.

        Raises:
            ValueError: If ``nj`` is below 1.
        """
        if nj < 1:
            raise ValueError(f"nj must be at least 1, got {nj}")
        super().__init__(
            score_config=score_config,
            outputs=outputs,
            wav_key=wav_key,
            ref_key=ref_key,
            text_key=text_key,
            use_gpu=use_gpu,
            io=io,
        )
        self.nj = nj

    def _run_scorer(self, cmd: List[str]) -> List[str]:
        """Run the scorer command over ``nj`` shards and join their records.

        Args:
            cmd: The single-process command :meth:`VersaMetric.compute`
                built; its ``--pred`` SCP is split into shards.

        Returns:
            The output lines that reported a failed metric, in order.

        Raises:
            subprocess.CalledProcessError: If a shard's scorer exits non-zero.
        """
        if self.nj == 1:
            return VersaMetric._run_scorer(cmd)

        pred_path = Path(cmd[_find_option_value_index(cmd, "--pred")])
        result_file = Path(cmd[_find_option_value_index(cmd, "--output_file")])
        with pred_path.open(encoding="utf-8") as f:
            lines = [line for line in f if line.strip()]

        rest = lines[1:]
        shards = [lines[:1]]
        for rank in range(min(self.nj, len(rest))):
            shards.append(rest[rank :: self.nj])
        logger.info("VERSA: %d utterances, %d process(es)", len(lines), len(shards) - 1)

        failures = self._run_shards(cmd, [0], shards)
        failures += self._run_shards(cmd, list(range(1, len(shards))), shards)

        with result_file.open("w", encoding="utf-8") as joined:
            for index in range(len(shards)):
                shard_file = self._get_shard_path(result_file, index)
                joined.write(shard_file.read_text(encoding="utf-8"))
        return failures

    @staticmethod
    def _get_shard_path(path: Path, index: int) -> Path:
        """Return ``<dir>/<stem>.<index><suffix>``, the shard's copy of ``path``."""
        return path.with_name(f"{path.stem}.{index}{path.suffix}")

    def _run_shards(
        self, cmd: List[str], indices: List[int], shards: List[List[str]]
    ) -> List[str]:
        """Score the shards ``indices`` in parallel and return their failure lines."""
        pred_index = _find_option_value_index(cmd, "--pred")
        result_index = _find_option_value_index(cmd, "--output_file")
        pred_path = Path(cmd[pred_index])
        result_file = Path(cmd[result_index])

        processes = []
        for index in indices:
            shard_pred = self._get_shard_path(pred_path, index)
            with shard_pred.open("w", encoding="utf-8") as f:
                f.writelines(shards[index])
            shard_cmd = list(cmd)
            shard_cmd[pred_index] = str(shard_pred)
            shard_cmd[result_index] = str(self._get_shard_path(result_file, index))
            shard_cmd += ["--rank", str(index)]
            log_path = result_file.parent / f"versa.{index}.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    shard_cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    # One thread per process: the shards share the CPUs.
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                )
            processes.append((index, process, log_path))

        # Wait for every shard before raising, so none is left running.
        for index, process, log_path in processes:
            process.wait()
        for index, process, log_path in processes:
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, process.args)

        failures: List[str] = []
        for index, process, log_path in processes:
            with log_path.open(encoding="utf-8") as log:
                for line in log:
                    if any(marker in line for marker in _VERSA_FAILURE_MARKERS):
                        failures.append(line.strip())
        return failures
