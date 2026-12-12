import multiprocessing as mp
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from espnet3.parallel.base_runner import BaseRunner
from espnet3.parallel.parallel import (
    _DASK_AVAILABLE,
    DictReturnWorkerPlugin,
    build_client,
    build_local_gpu_cluster,
    get_client,
    get_parallel_config,
    set_parallel,
    wrap_func_with_worker_env,
)

mp.set_start_method("fork", force=True)

pytestmark = pytest.mark.skipif(not _DASK_AVAILABLE, reason="Dask is not installed")


def _square(x):
    return x * x


def _add_bias(x, bias):
    return x + bias


def _worker_env():
    return {"bias": 4}


def _empty_worker_env():
    return {}


class LocalRunnerProvider:
    """Minimal provider used to exercise BaseRunner's local Dask path."""

    def build_env_local(self):
        return {}

    def build_worker_setup_fn(self):
        return _empty_worker_env


class LocalRunner(BaseRunner):
    """Persist input indices so the test can validate local shard dispatch."""

    @staticmethod
    def forward(idx, **_kwargs):
        return idx

    @staticmethod
    def open_writers(shard_dir, **_kwargs):
        return {"path": Path(shard_dir) / "records.txt", "records": []}

    @staticmethod
    def write_record(writers, result, state, **_kwargs):
        writers["records"].append(str(result))

    @staticmethod
    def close_writers(writers, state, **_kwargs):
        writers["path"].write_text(
            "\n".join(writers["records"]) + "\n", encoding="utf-8"
        )

    def merge(self, shard_dirs):
        return [
            int(line)
            for shard_dir in shard_dirs
            for line in (Path(shard_dir) / "records.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        ]


@pytest.fixture
def local_cfg():
    return OmegaConf.create(
        {
            "env": "local",
            "n_workers": 2,
            "options": {
                "threads_per_worker": 1,
                "processes": True,
            },
        }
    )


def test_set_parallel_copies_options_dict(local_cfg):
    set_parallel(local_cfg)
    got = get_parallel_config()
    local_cfg.options["threads_per_worker"] = 999
    assert got.options["threads_per_worker"] != 999


def test_build_client_local(local_cfg):
    client = build_client(local_cfg)
    try:
        futs = client.map(_square, range(5))
        out = client.gather(futs)
        assert out == [0, 1, 4, 9, 16]
    finally:
        client.close()


def test_base_runner_uses_local_cluster_workers(local_cfg, tmp_path):
    """``env: local`` must use ``n_workers`` instead of falling back to serial."""
    set_parallel(local_cfg)
    output_dir = tmp_path / "runner"

    result = LocalRunner(LocalRunnerProvider(), output_dir=output_dir, resume=False)(
        range(4)
    )

    assert sorted(result) == [0, 1, 2, 3]
    assert sorted(path.name for path in output_dir.glob("split.*")) == [
        "split.0",
        "split.1",
    ]


def test_get_client_registers_worker_env(local_cfg):
    with get_client(local_cfg, setup_fn=_worker_env) as client:
        futs = client.map(
            wrap_func_with_worker_env(_add_bias),
            [1, 2, 3],
        )
        assert client.gather(futs) == [5, 6, 7]


def test_worker_env_conflict_detection(local_cfg):
    with get_client(local_cfg, setup_fn=_worker_env) as client:
        futs = client.map(
            wrap_func_with_worker_env(_add_bias),
            [1],
            bias=10,
        )
        with pytest.raises(ValueError, match="Argument conflict"):
            client.gather(futs)


def test_worker_plugin_setup_must_return_dict():
    plugin = DictReturnWorkerPlugin(setup_fn=lambda: 123)

    class DummyWorker:
        plugins = {}
        id = "dummy"

    with pytest.raises(ValueError, match="setup_fn must return a dict"):
        plugin.setup(DummyWorker())


def test_local_cluster_defaults_to_one_thread_per_worker():
    """LocalCluster defaults to one thread per worker unless explicitly overridden."""
    default_cfg = OmegaConf.create(
        {"env": "local", "n_workers": 1, "options": {"processes": False}}
    )
    client = build_client(default_cfg)
    try:
        workers = client.scheduler_info()["workers"]
        assert [info["nthreads"] for info in workers.values()] == [1]
    finally:
        cluster = client.cluster
        client.close()
        if cluster is not None:
            cluster.close()

    explicit_cfg = OmegaConf.create(
        {
            "env": "local",
            "n_workers": 1,
            "options": {"processes": False, "threads_per_worker": 2},
        }
    )
    client = build_client(explicit_cfg)
    try:
        workers = client.scheduler_info()["workers"]
        assert [info["nthreads"] for info in workers.values()] == [2]
    finally:
        cluster = client.cluster
        client.close()
        if cluster is not None:
            cluster.close()


def test_multithreaded_worker_serializes_shared_model_access(tmp_path):
    """Shards on a multi-threaded worker must not enter a shared model concurrently."""

    class _NonThreadSafeModel:
        def __init__(self):
            self._state_lock = threading.Lock()
            self._active = 0
            self.max_active = 0

        def decode(self, idx):
            with self._state_lock:
                self._active += 1
                self.max_active = max(self.max_active, self._active)
                if self._active > 1:
                    raise RuntimeError("concurrent access to shared worker model")
            try:
                time.sleep(0.05)
                return idx * 2
            finally:
                with self._state_lock:
                    self._active -= 1

    def _build_model_env():
        return {"model": _NonThreadSafeModel()}

    class _ModelProvider:
        def build_env_local(self):
            return _build_model_env()

        def build_worker_setup_fn(self):
            return _build_model_env

    class _ModelRunner(LocalRunner):
        @staticmethod
        def forward(idx, model, **_kwargs):
            return model.decode(idx)

    cfg = OmegaConf.create(
        {
            "env": "local",
            "n_workers": 1,
            "options": {"processes": False, "threads_per_worker": 2},
        }
    )
    set_parallel(cfg)
    output_dir = tmp_path / "mt_runner"
    runner = _ModelRunner(_ModelProvider(), output_dir=output_dir, resume=False)
    shards = [
        {"shard_id": 0, "items": [0, 1]},
        {"shard_id": 1, "items": [2, 3]},
    ]
    runner._run_parallel_dask(shards)
    shard_dirs = runner._get_completed_shard_dirs(shards)
    result = runner.merge(shard_dirs)

    assert sorted(result) == [0, 2, 4, 6]


def test_worker_plugin_setup_not_reinvoked_across_threads():
    """Cached plugin env is reused without calling setup_fn twice or racing."""
    setup_calls = 0
    active = 0
    max_active = 0
    state_lock = threading.Lock()

    def setup_fn():
        nonlocal setup_calls
        setup_calls += 1
        return {"bias": 10}

    class _DummyWorker:
        def __init__(self):
            self.plugins = {}
            self.id = "worker-0"

    worker = _DummyWorker()
    plugin = DictReturnWorkerPlugin(setup_fn=setup_fn)
    plugin.setup(worker)
    # Simulate newer Dask versions retaining the plugin under plugins["env"].
    worker.plugins["env"] = plugin

    def task(x, bias):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.02)
            return x + bias
        finally:
            with state_lock:
                active -= 1

    wrapped = wrap_func_with_worker_env(task)
    results = []
    errors = []

    def run(i):
        try:
            results.append(wrapped(i))
        except Exception as exc:
            errors.append(exc)

    with patch("distributed.worker.get_worker", return_value=worker):
        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors
    assert sorted(results) == [10, 11, 12, 13]
    assert setup_calls == 1
    assert max_active == 1


def test_build_local_gpu_cluster_defaults_to_one_thread_per_worker():
    """LocalCUDACluster defaults to one thread per worker unless overridden."""
    captured = []

    def fake_cuda_cluster(**kwargs):
        captured.append(kwargs)
        return ("cluster", kwargs)

    def fake_client(cluster):
        return ("client", cluster)

    with (
        patch("espnet3.parallel.parallel.torch.cuda.device_count", return_value=2),
        patch(
            "espnet3.parallel.parallel.LocalCUDACluster", side_effect=fake_cuda_cluster
        ),
        patch("espnet3.parallel.parallel.Client", side_effect=fake_client),
    ):
        default_opts = {}
        client = build_local_gpu_cluster(2, default_opts)
        assert client == (
            "client",
            ("cluster", {"n_workers": 2, "threads_per_worker": 1}),
        )
        assert default_opts == {}

        client_none = build_local_gpu_cluster(2, None)
        assert client_none == (
            "client",
            ("cluster", {"n_workers": 2, "threads_per_worker": 1}),
        )

        explicit_opts = {"threads_per_worker": 3, "rmm_pool_size": "1GB"}
        client_explicit = build_local_gpu_cluster(2, explicit_opts)
        assert client_explicit == (
            "client",
            (
                "cluster",
                {
                    "n_workers": 2,
                    "threads_per_worker": 3,
                    "rmm_pool_size": "1GB",
                },
            ),
        )
        assert explicit_opts == {"threads_per_worker": 3, "rmm_pool_size": "1GB"}

    assert len(captured) == 3


def test_wrap_func_with_worker_env_lazy_plugin_init_and_validation():
    """Unresolved plugin in worker.plugins is lazily initialized once and validated."""
    setup_calls = 0

    def setup_fn():
        nonlocal setup_calls
        setup_calls += 1
        time.sleep(0.02)
        return {"bias": 7}

    class _DummyWorker:
        def __init__(self, plugin):
            self.plugins = {"env": plugin}
            self.id = "worker-lazy"

    worker = _DummyWorker(DictReturnWorkerPlugin(setup_fn=setup_fn))
    wrapped = wrap_func_with_worker_env(_add_bias)
    results = []
    errors = []

    def run(i):
        try:
            results.append(wrapped(i))
        except Exception as exc:
            errors.append(exc)

    with patch("distributed.worker.get_worker", return_value=worker):
        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors
    assert sorted(results) == [7, 8, 9, 10]
    assert setup_calls == 1
    assert worker.plugins["env"] == {"bias": 7}

    bad_worker = _DummyWorker(DictReturnWorkerPlugin(setup_fn=lambda: "not-a-dict"))
    with patch("distributed.worker.get_worker", return_value=bad_worker):
        with pytest.raises(ValueError, match="setup_fn must return a dict"):
            wrapped(1)


def test_wrap_func_with_worker_env_kwargs_conflict_and_reentrancy():
    """In-process wrapper handles **kwargs, conflicts, filtering, and reentrancy."""

    class _DummyWorker:
        def __init__(self):
            self.plugins = {"env": {"bias": 4, "scale": 2}}
            self.id = "worker-env"

    worker = _DummyWorker()

    def var_kw_task(x, **kwargs):
        return (x + kwargs["bias"]) * kwargs["scale"] + kwargs["offset"]

    def fixed_sig_task(x, bias, extra=0):
        return x + bias + extra

    inner = wrap_func_with_worker_env(fixed_sig_task)

    def nested_task(x, scale):
        return inner(x) * scale

    wrapped_var_kw = wrap_func_with_worker_env(var_kw_task)
    wrapped_fixed = wrap_func_with_worker_env(fixed_sig_task)
    wrapped_nested = wrap_func_with_worker_env(nested_task)

    with patch("distributed.worker.get_worker", return_value=worker):
        assert wrapped_var_kw(3, offset=1) == 15
        assert wrapped_fixed(3, extra=5) == 12
        # Nested wrapped call re-acquires the same worker's RLock without deadlocking.
        assert wrapped_nested(3) == 14

        with pytest.raises(ValueError, match="Argument conflict"):
            wrapped_var_kw(3, bias=9, offset=1)

        with pytest.raises(ValueError, match="Argument conflict"):
            wrapped_fixed(3, bias=9)
