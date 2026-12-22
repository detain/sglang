# TODO(merge8): entry=B5 zone=merge8-conflict resolution=keep-fork: the FORK's deliberate-era region content is PRESERVED; upstream's ~? theirs-delta for this file must be FOLDED in. Sources:
#   /tmp/opencode/merge8-dossier/replant/test_registered_unit_model_executor_model_runner_components_test_cuda_graph_setup.py.{ours-dropped,theirs}.txt
#   (base->ours fork delta = re-plant source; base->theirs upstream delta = fold source).
import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    _align_pipeline_layers,
    capture_decode_graph,
    has_standard_gqa_for_all_local_layers,
    index_attention_layers_by_global_id,
    release_graph_runners,
)
from sglang.srt.model_executor.runner import (
    DecodeCudaGraphRunner,
    EagerRunner,
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _publish_graph_config(request, *, prefill_backend, decode_backend):
    # The worker's ServerArgs record only carries the raw flag value; the
    # resolved config lives in the exec bag, which is what the prewarm reads.
    override = get_context().override_server_args(
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=prefill_backend),
            decode=SimpleNamespace(backend=decode_backend),
        ),
    )
    override.install()
    request.addfinalizer(override.restore)


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("gathered_buffer_required", [False, True])
@pytest.mark.parametrize(
    "cp_size,dispatch,overrides,model_overrides,expected",
    [
        (1, False, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (8, False, {}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (4, True, {}, {}, {1: [4, 8], 6: [2, 4, 8]}),
        (8, True, {"enable_lora": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_layernorm_sp": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_quant_communications": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"q_lora_rank": None}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"index_topk": None}, {1: [8], 6: [4, 8]}),
    ],
)
def test_cp_decode_dispatch_capture_buckets(
    width,
    gathered_buffer_required,
    cp_size,
    dispatch,
    overrides,
    model_overrides,
    expected,
):
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    hf_config = SimpleNamespace(
        **{
            "architectures": ["GlmMoeDsaForCausalLM"],
            "index_topk": 2048,
            "q_lora_rank": 2048,
            **model_overrides,
        }
    )
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        req_to_token_pool=SimpleNamespace(size=8),
        server_args=SimpleNamespace(dllm_algorithm=None),
    )
    with get_context().override_server_args(
        tp_size=8,
        attn_cp_size=cp_size,
        enable_prefill_cp=cp_size > 1,
        enable_cp_decode_attn_tp=dispatch,
        cp_strategy="interleave",
        device="cuda",
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 2, 4, 8])
        ),
        **overrides,
    ):
        capture_bs, compile_bs = get_batch_sizes_to_capture(
            model_runner, width, gathered_buffer_required=gathered_buffer_required
        )
        # A gather has its own row-alignment contract. Dispatch must not
        # relax it, even when attention alone could run an unpadded graph.
        assert capture_bs == (
            {1: [8], 6: [4, 8]}[width] if gathered_buffer_required else expected[width]
        )
        assert compile_bs == []
        # Only the decode bucket builder opts out. Other users, including
        # startup capacity alignment, retain the original CP requirement.
        assert (
            get_cuda_graph_batch_size_alignment(gathered_buffer_required=False)
            == cp_size
        )


def test_standard_gqa_gate_uses_pipeline_local_layer_range():
    # PP rank owns layers [23, 46), while the full model has 92 layers.
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=23, start_layer=23, end_layer=46
    )
    assert not has_standard_gqa_for_all_local_layers(
        attention_layer_count=22, start_layer=23, end_layer=46
    )


def test_pipeline_attention_metadata_is_indexed_by_global_layer_id():
    layer23 = SimpleNamespace(layer_id=23)
    layer24 = SimpleNamespace(layer_id=24)
    companion24 = object()

    attention, companions = index_attention_layers_by_global_id(
        [layer23, layer24], [None, companion24]
    )

    assert len(attention) == 25
    assert all(layer is None for layer in attention[:23])
    assert attention[23] is layer23
    assert attention[24] is layer24
    assert companions[23] is None
    assert companions[24] is companion24


def test_reuse_tables_pass_through_but_distinct_duplicates_raise():
    looped = SimpleNamespace(layer_id=1)
    companion = object()
    attention_in = [SimpleNamespace(layer_id=0), looped, looped]
    companions_in = [None, companion, companion]

    attention, companions = index_attention_layers_by_global_id(
        attention_in, companions_in
    )

    assert attention is attention_in
    assert companions is companions_in

    with pytest.raises(ValueError, match="duplicate attention layer_id: 2"):
        index_attention_layers_by_global_id(
            [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=2)], [None, None]
        )


def test_shared_kv_layers_keep_distinct_graph_entries():
    from sglang.srt.layers.radix_attention import RadixAttention

    owner = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    shared = RadixAttention(4, 16, 1.0, 2, layer_id=0, graph_layer_id=1)
    attention, companions = index_attention_layers_by_global_id(
        [owner, shared], [None, None]
    )
    assert attention == [owner, shared]
    assert companions == [None, None]
    assert shared.layer_id == owner.layer_id == 0

    duplicate = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    with pytest.raises(ValueError, match="duplicate attention layer_id: 0"):
        index_attention_layers_by_global_id([owner, duplicate], [None, None])


def test_release_graph_runners_frees_only_graph_runners(monkeypatch, caplog):
    """Eager and CPU runners have no graph backend, each runner is freed once,
    and with nothing to free the device is left alone (shutdown calls this on
    every platform). Anything that is not a runner is reported: its graphs,
    if any, cannot be freed here."""
    events = []
    monkeypatch.setattr(
        cuda_graph_setup,
        "current_platform",
        SimpleNamespace(synchronize=lambda: events.append("synchronize")),
    )

    def graph_runner(runner_cls, name):
        return MagicMock(
            spec=runner_cls,
            backend=SimpleNamespace(cleanup=lambda: events.append(f"cleanup {name}")),
        )

    decode = graph_runner(DecodeCudaGraphRunner, "decode")
    released = release_graph_runners(
        runners=(
            graph_runner(PrefillCudaGraphRunner, "prefill"),
            None,
            decode,
            # A runner listed twice (an active adaptive state's) is freed once.
            decode,
        )
    )
    assert released == 2
    assert events == [
        "synchronize",
        "cleanup prefill",
        "cleanup decode",
        "synchronize",
    ]

    events.clear()
    with caplog.at_level(logging.WARNING, logger=cuda_graph_setup.logger.name):
        released = release_graph_runners(
            runners=(MagicMock(spec=EagerRunner), MagicMock(spec=CPUGraphRunner), None)
        )
        assert caplog.records == []
        released += release_graph_runners(runners=(SimpleNamespace(runners=[]),))
    assert released == 0
    assert events == []
    assert [r.getMessage() for r in caplog.records] == [
        "Not releasing graphs held by SimpleNamespace: not a graph runner"
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_standard_gqa_gate_is_unchanged_without_pipeline_parallelism():
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=92, start_layer=0, end_layer=92
    )


def test_draft_startup_preserves_runner_local_capture_sizes(monkeypatch, caplog):
    """Startup must not reject local draft buckets using global TP alignment."""
    from sglang.srt.layers import dp_attention
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    capture_bs = [1, 2, 3, 4, 8]
    # The capture decision reads the graph configuration and the MoE backends
    # out of the bags.
    override = get_context().override_server_args(
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=capture_bs)
        ),
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
    )
    override.install()

    class CustomGraphRunner:
        def __init__(self, model_runner):
            self.model_runner = model_runner
            self.capture_bs, _ = get_batch_sizes_to_capture(
                model_runner, 7, gathered_buffer_required=False
            )

    class TestModelRunner:
        is_generation = True
        device = "cuda"
        gpu_id = 0
        is_draft_worker = True
        spec_algorithm = SimpleNamespace(is_speculative=lambda: True)
        server_args = SimpleNamespace(model_impl="auto", dllm_algorithm=None)
        req_to_token_pool = SimpleNamespace(size=32)

        def decode_num_tokens_per_req(self):
            return 7

        def _decode_cuda_graph_runner_cls(self):
            return CustomGraphRunner

    model_runner = TestModelRunner()
    monkeypatch.setattr(cuda_graph_setup, "check_cuda_graph_backend", lambda *_: False)
    monkeypatch.setattr(cuda_graph_setup, "get_available_gpu_memory", lambda *_: 10.0)
    monkeypatch.setattr(dp_attention, "require_gathered_buffer", lambda: True)
    monkeypatch.setattr(
        dp_attention,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=16, attn_cp_size=1),
    )
    monkeypatch.setattr(
        cuda_graph_setup.current_platform, "is_out_of_tree", lambda: False
    )

    try:
        with caplog.at_level("INFO", logger=cuda_graph_setup.__name__):
            capture = capture_decode_graph(model_runner=model_runner)

        assert isinstance(capture.runner, CustomGraphRunner)
        assert capture.runner.model_runner is model_runner
        assert capture.runner.capture_bs == capture_bs
        assert f"bs={capture_bs}" in caplog.text
    finally:
        override.restore()


def test_align_pipeline_layers_uses_absolute_indices():
    class PipelineStage:
        start_layer = 3
        end_layer = 5
        layers = [object()] * 8

    local_layers = ["layer-3", "layer-4"]
    assert _align_pipeline_layers(local_layers, PipelineStage()) == [
        None,
        None,
        None,
        "layer-3",
        "layer-4",
        None,
        None,
        None,
    ]
    full_model = SimpleNamespace(layers=local_layers)
    assert _align_pipeline_layers(local_layers, full_model) == local_layers
    with pytest.raises(AssertionError, match="together"):
        _align_pipeline_layers(
            local_layers, SimpleNamespace(start_layer=0, layers=local_layers)
        )


def test_cuda_graph_prewarm_delegates_to_the_language_model(monkeypatch, request):
    _publish_graph_config(request, prefill_backend="full", decode_backend="piecewise")
    prewarm = MagicMock(name="prewarm_cuda_graphs")
    language_model = SimpleNamespace(prewarm_cuda_graphs=prewarm)
    runner = SimpleNamespace(
        device="cuda",
        model=object(),
    )
    monkeypatch.setattr(
        cuda_graph_setup, "resolve_language_model", lambda _: language_model
    )
    monkeypatch.setattr(
        cuda_graph_setup, "is_sm120_supported", lambda: True, raising=False
    )

    cuda_graph_setup._prewarm_model_cuda_graphs(runner, capture_decode_cuda_graph=True)

    prewarm.assert_called_once_with(runner, capture_decode_cuda_graph=True)


def test_cuda_graph_prewarm_is_required_for_ple_offload(monkeypatch, request):
    _publish_graph_config(request, prefill_backend="full", decode_backend="piecewise")
    runner = SimpleNamespace(
        device="cuda",
        model=object(),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(ple_offload_embedding=True)
        ),
    )
    monkeypatch.setattr(
        cuda_graph_setup,
        "resolve_language_model",
        lambda _: SimpleNamespace(),
    )
    monkeypatch.setattr(
        cuda_graph_setup, "is_sm120_supported", lambda: True, raising=False
    )

    with pytest.raises(RuntimeError, match="PLE offload.*prewarm_cuda_graphs"):
        cuda_graph_setup._prewarm_model_cuda_graphs(
            runner, capture_decode_cuda_graph=True
        )


def test_cuda_graph_prewarm_does_not_reach_non_sm120_models(monkeypatch):
    prewarm = MagicMock(name="prewarm_cuda_graphs")
    runner = SimpleNamespace(
        device="cuda",
        model=SimpleNamespace(prewarm_cuda_graphs=prewarm),
    )
    monkeypatch.setattr(cuda_graph_setup, "resolve_language_model", lambda model: model)
    monkeypatch.setattr(
        cuda_graph_setup, "is_sm120_supported", lambda: False, raising=False
    )

    cuda_graph_setup._prewarm_model_cuda_graphs(runner, capture_decode_cuda_graph=True)

    prewarm.assert_not_called()


def test_cuda_graph_prewarm_does_not_reach_sm121_models(monkeypatch):
    prewarm = MagicMock(name="prewarm_cuda_graphs")
    runner = SimpleNamespace(
        device="cuda",
        model=SimpleNamespace(prewarm_cuda_graphs=prewarm),
    )
    monkeypatch.setattr(cuda_graph_setup, "resolve_language_model", lambda model: model)
    monkeypatch.setattr(
        cuda_graph_setup, "is_sm120_supported", lambda: True, raising=False
    )
    monkeypatch.setattr(cuda_graph_setup, "is_sm121", lambda: True, raising=False)

    cuda_graph_setup._prewarm_model_cuda_graphs(runner, capture_decode_cuda_graph=True)

    prewarm.assert_not_called()


def test_capture_cuda_graphs_prewarms_before_prefill_capture(monkeypatch):
    # The capture path reads the forward-hooks and symm-mem decisions out of
    # the bags, so publish them instead of faking them on the runner.
    override = get_context().override_server_args(
        forward_hooks=None,
        enable_symm_mem=False,
    )
    override.install()

    runner = SimpleNamespace(
        device="cpu",
        model=object(),
        model_config=SimpleNamespace(quantization=None),
        is_draft_worker=False,
        server_args=SimpleNamespace(
            moe_runner_backend="cutlass",
            moe_a2a_backend="none",
        ),
        forward_stream=None,
        canary_manager=None,
    )
    eager_runner = object()
    calls = MagicMock()
    prewarm = calls.prewarm
    capture_prefill = calls.capture_prefill
    prefill = cuda_graph_setup.GraphCapture(
        runner=eager_runner,
        memory_phase="prefill",
        memory_usage_gb=0,
        capture_time=0,
    )
    monkeypatch.setattr(
        cuda_graph_setup.GraphSharedOutput,
        "create_for_model_runner",
        lambda _: object(),
    )
    monkeypatch.setattr(cuda_graph_setup, "EagerRunner", lambda _, **__: eager_runner)
    monkeypatch.setattr(cuda_graph_setup, "_prewarm_model_cuda_graphs", prewarm)
    capture_prefill.return_value = prefill
    monkeypatch.setattr(cuda_graph_setup, "capture_prefill_graph", capture_prefill)
    monkeypatch.setattr(
        cuda_graph_setup, "prealloc_symmetric_memory_pool", lambda **_: None
    )

    try:
        cuda_graph_setup.capture_cuda_graphs(
            model_runner=runner, capture_decode_cuda_graph=False
        )

        assert calls.mock_calls[:2] == [
            call.prewarm(runner, capture_decode_cuda_graph=False),
            call.capture_prefill(model_runner=runner, eager_runner=eager_runner),
        ]
    finally:
        override.restore()


def test_elastic_recapture_prewarms_before_decode_capture(monkeypatch):
    # Elastic EP defers the decode capture of a scale joiner, so the recapture
    # is the first place its decode JIT kernels can be compiled outside capture.
    runner = SimpleNamespace(device="cuda", _kernel_warmed_up=True)
    calls = MagicMock()
    decode = cuda_graph_setup.GraphCapture(
        runner=object(),
        memory_phase="decode",
        memory_usage_gb=0,
        capture_time=0,
    )
    calls.capture_decode.return_value = decode
    monkeypatch.setattr(
        # Stub sync (merge-#7 B2): the merged recapture publishes the budget with
        # the joined=True kwarg; the order pin below is unchanged.
        cuda_graph_setup,
        "refresh_deep_gemm_layout_memory_budget",
        lambda *_, **__: None,
    )
    monkeypatch.setattr(cuda_graph_setup, "_prewarm_model_cuda_graphs", calls.prewarm)
    monkeypatch.setattr(cuda_graph_setup, "capture_decode_graph", calls.capture_decode)
    monkeypatch.setattr(cuda_graph_setup.current_platform, "synchronize", lambda: None)

    assert cuda_graph_setup.recapture_elastic_cuda_graph(model_runner=runner) is decode
    assert calls.mock_calls[:2] == [
        call.prewarm(runner, capture_decode_cuda_graph=True),
        call.capture_decode(model_runner=runner),
    ]


def test_cuda_graph_prewarm_skips_when_both_phases_are_disabled(monkeypatch, request):
    _publish_graph_config(
        request, prefill_backend="disabled", decode_backend="disabled"
    )
    prewarm = MagicMock(name="prewarm_cuda_graphs")
    runner = SimpleNamespace(
        device="cuda",
        model=SimpleNamespace(prewarm_cuda_graphs=prewarm),
    )
    monkeypatch.setattr(cuda_graph_setup, "resolve_language_model", lambda model: model)
    monkeypatch.setattr(
        cuda_graph_setup, "is_sm120_supported", lambda: True, raising=False
    )

    cuda_graph_setup._prewarm_model_cuda_graphs(runner, capture_decode_cuda_graph=True)

    prewarm.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
