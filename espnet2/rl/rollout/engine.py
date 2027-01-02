# Copyright 2026 Haoran Wang
# SPDX-License-Identifier: Apache-2.0
"""Rollout engines and their shared SGLang settings for the ESPnet RL families.

Every family runs its rollout engine in its own process with one device, so
the settings that keep inference numerically comparable to the native actor
are the same everywhere. A family adds only what its own model needs, and a
recipe overrides anything that is not part of that native contract.
"""

import json
import os
from pathlib import Path

from ..utils import resolve_callable

# Deterministic, cache-free execution so engine log probabilities stay
# comparable with the native actor's own forward pass. One device per replica
# means tensor parallelism is always one.
SHARED_DEFAULTS = {
    "tp_size": 1,
    "disable_cuda_graph": True,
    "disable_radix_cache": True,
    "log_level": "info",
}
# Every family freezes these. The seed is fixed per replica for the engine's
# whole life; its RNG then advances from batch to batch, so the candidates of
# a group and of successive updates differ, and replicas never repeat each
# other.
SHARED_FROZEN = ("model_path", "dtype", "tp_size", "random_seed")


def engine_kwargs(config, replica, *, defaults=None, frozen=()):
    """Resolve the engine settings for one rollout replica.

    ``defaults`` carries the family's own settings and ``frozen`` names the
    ones that define its native execution contract: a recipe may repeat such
    a value but never change it. ``rollout_mem_fraction`` is the uniform way
    to size a collocated engine, so it may not disagree with an explicit
    ``mem_fraction_static`` in ``sglang_engine_kwargs``.
    """
    resolved = dict(SHARED_DEFAULTS)
    resolved.update(defaults or {})
    resolved["random_seed"] = config.seed + replica
    frozen = tuple(SHARED_FROZEN) + tuple(frozen)
    overrides = dict(config.sglang_engine_kwargs)
    if config.rollout_mem_fraction is not None:
        requested = overrides.get("mem_fraction_static", config.rollout_mem_fraction)
        if requested != config.rollout_mem_fraction:
            raise ValueError(
                "rollout_mem_fraction and sglang_engine_kwargs.mem_fraction_static "
                "disagree"
            )
        # Injected before the contract check so a family that freezes its
        # memory fraction still rejects an attempt to resize the engine.
        overrides["mem_fraction_static"] = config.rollout_mem_fraction
    conflicts = [
        name
        for name in frozen
        if name in overrides and overrides[name] != resolved.get(name)
    ]
    if conflicts:
        raise ValueError(
            "sglang_engine_kwargs cannot change the native execution contract: "
            + ", ".join(sorted(conflicts))
        )
    resolved.update(overrides)
    fraction = resolved.get("mem_fraction_static")
    if fraction is not None and not 0 < fraction < 1:
        raise ValueError("mem_fraction_static must lie in (0, 1)")
    return resolved


def fit_context(config, defaults, width):
    """Size ``config``'s engine for requests of up to ``width`` tokens.

    The engine keeps its recipe's KV budget, as an evaluation with longer
    prompts or responses needs: a longer context_length runs proportionally
    fewer requests, so
    max_running_requests x context_length, which the recipe fitted to its KV
    pool, does not grow.
    """
    settings = {**defaults, **config.sglang_engine_kwargs}
    context = settings.get("context_length")
    running = settings.get("max_running_requests")
    if context is None or running is None or width <= context:
        return
    config.sglang_engine_kwargs = {
        **config.sglang_engine_kwargs,
        "context_length": width,
        "max_running_requests": max(1, running * context // width),
    }


def engine_defaults(engine_class, config):
    """``engine_class``'s own settings for ``config``, without starting it.

    A family may compute them from the configuration (Bagpiper and OpusLM take
    the engine's dtype from it), so they are read from an instance that holds
    only ``config``.
    """
    engine = object.__new__(engine_class)
    engine.config = config
    return dict(getattr(engine, "defaults", {}))


class RolloutEngine:
    """An architecture's inference engine, alive for a whole run.

    The rollout process builds it from the first exported policy, loads every
    later export in place with ``update`` and asks it for one batch per
    ``generate``. ``directory`` is this engine's private scratch directory.
    """

    def __init__(self, config, model_path, *, directory, replica=0):
        self.config, self.directory, self.replica = config, Path(directory), replica

    def update(self, model_path):
        raise NotImplementedError

    def generate(self, sources, rollout_id):
        """Return ``config.group_size`` generations per source.

        They are grouped by source in the order given, in the generation
        schema used today.
        """
        raise NotImplementedError

    def release(self):
        """Give memory back to a GPU this engine shares with a training rank.

        The next ``update`` takes back whatever it needs.
        """

    def close(self):
        pass


class SGLangRolloutEngine(RolloutEngine):
    # The family's own settings and the names that define its native
    # execution contract (see engine_kwargs).
    defaults = {}
    frozen = ()
    # A memory-saver engine releases its weights and KV pool as well; it then
    # holds no policy until update() resumes them and loads the next one.
    memory_saver = released = False
    publication_kv_released = False
    # The file, in the engine directory, from which the family's SGLang
    # model reads each batch's prepared sources; the model finds it
    # through json_model_override_args. None if the model reads none.
    sources_file = None
    # SGLANG_RETURN_ORIGINAL_LOGPROB, read when SGLang's scheduler
    # imports its sampler. True for a model that divides the logits by
    # the temperature itself, which SGLang then samples at 1: the reported
    # log probability is the log_softmax of exactly the logits the learner
    # scores. False reports log(softmax(logits / T)). None leaves it unset.
    original_logprob = None
    # A float32 engine on Triton kernels: Triton's TF32 default would put
    # float32 attention at the drift gate, so it computes in IEEE float32
    # and accepts only an attention backend that does.
    triton_fp32 = False
    # How errors name the family.
    family_name = "SGLang"

    def __init__(self, config, model_path, *, directory, replica=0):
        if self.original_logprob is not None:
            os.environ["SGLANG_RETURN_ORIGINAL_LOGPROB"] = (
                "1" if self.original_logprob else "0"
            )
        if self.triton_fp32 and config.dtype == "float32":
            os.environ.update(TRITON_F32_DEFAULT="ieee", NVIDIA_TF32_OVERRIDE="0")
        super().__init__(config, model_path, directory=directory, replica=replica)
        from sglang import Engine

        settings = self.settings(model_path)
        self.memory_saver = bool(settings.get("enable_memory_saver"))
        self.context_length = settings.get("context_length")
        self.engine = Engine(**settings)

    @property
    def sources_path(self):
        return self.directory / self.sources_file

    def settings(self, model_path):
        settings = engine_kwargs(
            self.config,
            self.replica,
            defaults=dict(self.defaults, model_path=str(model_path)),
            frozen=self.frozen,
        )
        if self.triton_fp32 and self.config.dtype == "float32":
            if settings["attention_backend"] not in ("triton", "torch_native"):
                raise ValueError(
                    f"float32 {self.family_name} needs triton or "
                    "torch_native attention"
                )
        if self.sources_file is not None:
            overrides = json.loads(settings.get("json_model_override_args", "{}"))
            overrides["espnet_rollout_sources"] = str(self.sources_path.resolve())
            settings["json_model_override_args"] = json.dumps(overrides)
        return settings

    def request(self, rids, **request):
        """Submit one request per id and return the answers in request order.

        Any batch whose answers are not exactly those is refused.
        """
        outputs = self.engine.generate(rid=rids, return_logprob=True, **request)
        if isinstance(outputs, dict):
            outputs = [outputs]
        if [output["meta_info"]["id"] for output in outputs] != list(rids):
            raise RuntimeError(
                f"SGLang returned incomplete {self.family_name} prompt groups"
            )
        return outputs

    def check_kv_pool(self):
        """Fail unless SGLang can never retract a running request.

        SGLang retracts running requests when its KV pool runs out and
        recomputes them from token ids alone, without the input embeddings
        or secondary streams a family gave them. Each request stays within
        context_length tokens (check_request), so the pool must hold
        max_running_requests such requests at once.
        """
        if self.context_length is None:
            raise ValueError("sglang_engine_kwargs must bound context_length")
        info = self.engine.get_server_info()
        pool = info["max_total_num_tokens"]
        running = info["internal_states"][0]["effective_max_running_requests_per_dp"]
        page = info.get("page_size") or 1
        width = -(-self.context_length // page) * page
        print(
            f"SGLang KV pool: {pool} tokens for at most {running} running requests "
            f"of up to {self.context_length} tokens",
            flush=True,
        )
        if running * width > pool:
            raise ValueError(
                f"{running} running requests of context_length {self.context_length} "
                f"need {running * width} KV tokens but the pool holds {pool}: lower "
                f"max_running_requests to {pool // width} or context_length, so "
                "that SGLang never retracts a request"
            )

    def check_request(self, prompt_tokens, max_new_tokens):
        """Fail unless the longest request fits context_length.

        SGLang would reject a longer one, or silently shorten an embedded
        prompt's budget.
        """
        # SGLang keeps prompt + max_new_tokens below context_length - 1.
        if prompt_tokens + max_new_tokens > self.context_length - 2:
            raise ValueError(
                f"A prompt of {prompt_tokens} tokens and {max_new_tokens} new "
                f"tokens exceed context_length {self.context_length} - 2"
            )

    def update(self, model_path):
        if self.released:
            # The resumed pages hold no weights until the load below.
            self.engine.resume_memory_occupation()
            self.released = False
        # Every export holds the complete policy; SGLang streams it into the
        # model's own load_weights and flushes the idle engine's caches.
        success, message, _ = self.engine.update_weights_from_disk(str(model_path))
        if not success:
            raise RuntimeError(f"SGLang could not load {model_path}: {message}")

    def _weight_session(self, method):
        """Open or close SGLang's weight-update session where it has one.

        SGLang v0.5.21 accepts weight updates only between
        ``begin_weight_update()`` and ``end_weight_update()``; earlier
        versions have neither call and need nothing here.
        """
        call = getattr(self.engine, method, None)
        if call is None:
            return
        success, message = call()
        if not success:
            raise RuntimeError(f"SGLang {method} failed: {message}")

    def weight_update(self, method, args, kwargs):
        """Expose Miles' existing SGLang control calls to the socket client."""
        from .weights import HASH_KIND

        receipt = self.directory / "sources.weights.json"
        if method == "begin":
            (identity,) = args
            if getattr(self, "expected_weights", None) is not None:
                raise ValueError("A native weight update is already in progress")
            if identity["hash_kind"] != HASH_KIND:
                raise ValueError("Unknown native weight digest protocol")
            if self.memory_saver:
                # Miles onloads weights before publication and KV/graphs only
                # afterwards. A full receive buffer must fit beside the model.
                if self.released:
                    self.engine.resume_memory_occupation(tags=["weights"])
                else:
                    self.engine.release_memory_occupation(
                        tags=["kv_cache", "cuda_graph"]
                    )
                self.publication_kv_released = True
                self.released = False
            receipt.unlink(missing_ok=True)
            self._weight_session("begin_weight_update")
            self.expected_weights = dict(identity)
            return {}
        if method == "finish":
            import json

            (identity,) = args
            self._weight_session("end_weight_update")
            if (
                identity != self.expected_weights
                or json.loads(receipt.read_text()) != identity
            ):
                raise ValueError("Rollout acknowledgment differs from verified tensors")
            if self.publication_kv_released:
                # SG's per-update flush keeps allocator blocks by default.
                # Return the completed full receive buffer before remapping KV.
                result = self.engine.flush_cache()
                if not result.success:
                    raise RuntimeError(
                        f"SGLang kept its receive buffer: {result.message}"
                    )
                self.engine.resume_memory_occupation(tags=["kv_cache", "cuda_graph"])
                self.publication_kv_released = False
            self.expected_weights = None
            return dict(identity)
        if method not in (
            "init_weights_update_group",
            "destroy_weights_update_group",
            "update_weights_from_tensor",
            "update_weights_from_distributed",
        ):
            raise ValueError(f"Unknown Miles weight operation {method}")
        kwargs = dict(kwargs)
        if kwargs.pop("selector", "all") != "all":
            raise ValueError("Native weight transfer requires the complete policy")
        if method == "update_weights_from_tensor":
            from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput

            kwargs["flush_cache"] = True
            request = UpdateWeightsFromTensorReqInput(**kwargs)
            result = self.engine.loop.run_until_complete(
                self.engine.tokenizer_manager.update_weights_from_tensor(request, None)
            )
        else:
            if "dtypes" in kwargs:
                kwargs["dtypes"] = [
                    str(t).removeprefix("torch.") for t in kwargs["dtypes"]
                ]
                kwargs["shapes"] = [list(shape) for shape in kwargs["shapes"]]
            result = getattr(self.engine, method)(*args, **kwargs)
        success, message = result
        if not success:
            raise RuntimeError(f"SGLang weight update failed: {message}")
        return {"success": success, "message": message}

    def release(self):
        # Waits until the scheduler is idle, then empties its allocator cache;
        # without the memory saver the weights and static KV pool stay.
        result = self.engine.loop.run_until_complete(
            self.engine.tokenizer_manager.flush_cache(timeout_s=60)
        )
        if not result.success:
            raise RuntimeError(f"SGLang kept its batch memory: {result.message}")
        if self.memory_saver:
            # The weights and KV pool go too: the next update resumes them
            # and loads a complete policy, so nothing needs a CPU backup.
            self.engine.release_memory_occupation()
            self.released = True

    def close(self):
        self.engine.shutdown()


class FunctionEngine(RolloutEngine):
    """A per-call generation function: the optional OWSM vLLM backend."""

    def __init__(self, config, model_path, *, directory, replica=0):
        super().__init__(config, model_path, directory=directory, replica=replica)
        self.function = resolve_callable(config.vllm_generate_factory)
        self.model_path = str(model_path)

    def update(self, model_path):
        self.model_path = str(model_path)

    def generate(self, sources, rollout_id):
        # The function reads nothing but the export directory it is given.
        return self.function(self.config, self.model_path, sources, rollout_id)


def engine_class(config):
    """Return the recipe's RolloutEngine class.

    The launchers resolve it first, so a wrong name fails before a policy is
    built or exported.
    """
    if config.rollout_backend != "sglang":
        resolve_callable(config.vllm_generate_factory)
        return FunctionEngine
    engine = resolve_callable(config.sglang_engine)
    if not (isinstance(engine, type) and issubclass(engine, RolloutEngine)):
        raise TypeError(f"{config.sglang_engine} is not a RolloutEngine")
    return engine
