import inspect
import sys

import pytest
import torch
import torch.nn.functional as F

import sglang.kernels.ops.gemm.hc_mix as hc_mix_triton
from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    _SM120_FUSED_MIX_MAX_ROWS,
    _get_hc_mix_config,
    _hc_mix_persistent_kernel,
    _hc_mix_persistent_kernel_sm120,
    _select_hc_mix_config,
    fused_hc_mix,
    fused_hc_mix_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320


def _reference_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Mirrors GatedResidual._mix_compute in hyperconnection.py."""
    x = hyper_input_normed.to(compute_dtype)
    t = F.silu(F.linear(x, w_down.to(compute_dtype)) / hc)
    u = torch.sigmoid(F.linear(t, w_up.to(compute_dtype)))
    return (u.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


def _make_inputs(num_tokens: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda")
    w_down = (
        torch.randn(LOWRANK, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.02
    )
    w_up = (
        torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, dtype=dtype, device="cuda") * 0.02
    )
    return x, w_down, w_up


_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 7, _FUSED_MIX_MAX_ROWS])
@requires_cuda
def test_fused_hc_mix_matches_reference(dtype, num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens, dtype)
    assert fused_hc_mix_supported(x, w_down, w_up)
    out = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(out.to(torch.float64), ref, **_TOLERANCES[dtype])


@requires_cuda
def test_fused_hc_mix_no_less_accurate_than_eager():
    """The fused kernel (fp32 accumulation throughout) must not be farther
    from the fp64 reference than the eager bf16 chain it replaces."""
    x, w_down, w_up = _make_inputs(8, torch.bfloat16)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    fused = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    eager = _reference_mix(
        x, w_down, w_up, HC_COUNT, HIDDEN_SIZE, compute_dtype=torch.bfloat16
    )
    fused_err = (fused.to(torch.float64) - ref).abs().max()
    eager_err = (eager.to(torch.float64) - ref).abs().max()
    assert fused_err <= eager_err * 1.5 + 1e-6


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [_SM120_FUSED_MIX_MAX_ROWS + 1, 64])
@requires_cuda
def test_sm120_fused_hc_mix_gate_rejects_old_mid_bucket(dtype, num_tokens):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120-specific row range")
    # S11 capped the SM120 fused bucket at _SM120_FUSED_MIX_MAX_ROWS (16): on
    # 188-SM parts the 80-CTA 17-64-row config lost to torch.compile by
    # 18-42%, so these rows must report unsupported and let
    # GatedResidual.mix fall back to the compiled path. 64 is the old bucket
    # bound (a row-count probe below the torch.compile prefill sizes, not a
    # structural constant).
    x, w_down, w_up = _make_inputs(num_tokens, dtype)
    assert not fused_hc_mix_supported(x, w_down, w_up)


@requires_cuda
def test_sm120_fused_hc_mix_graph_replay_stability(num_tokens):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120-specific launch geometry")
    x, w_down, w_up = _make_inputs(num_tokens, torch.bfloat16)
    for _ in range(3):
        fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    graph.replay()
    torch.cuda.synchronize()
    expected = out.clone()
    for _ in range(10_000):
        graph.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out, expected, rtol=0, atol=torch.finfo(torch.bfloat16).eps
    )


@requires_cuda
def test_fused_hc_mix_gate_rejects_prefill_rows():
    x, w_down, w_up = _make_inputs(_SM120_FUSED_MIX_MAX_ROWS + 1, torch.bfloat16)
    assert not fused_hc_mix_supported(x, w_down, w_up)


@requires_cuda
def test_fused_hc_mix_deterministic_inference_fallback(monkeypatch):
    x, w_down, w_up = _make_inputs(1, torch.bfloat16)
    monkeypatch.setattr(hc_mix_triton, "_deterministic_inference", lambda: True)
    assert not fused_hc_mix_supported(x, w_down, w_up)


@pytest.mark.parametrize(
    ("num_rows", "max_rows", "rows_pad", "num_ctas", "block_k", "num_warps"),
    [
        (1, 1, 16, 80, 256, 4),
        (2, 16, 16, 80, 256, 4),
        (_SM120_FUSED_MIX_MAX_ROWS, 16, 16, 80, 256, 4),
        # S11 removed the old 17-64 bucket (max_rows=rows_pad=64, block_k=128,
        # num_warps=8): its 80-CTA grid lost to torch.compile by 18-42% on
        # 188-SM parts. Rows above the cap select no config and fall through
        # to the compiled path. 64 = old bucket bound, kept as a row probe.
        (_SM120_FUSED_MIX_MAX_ROWS + 1, None, None, None, None, None),
        (64, None, None, None, None, None),
    ],
)
def test_sm120_hc_mix_dispatch_buckets(
    num_rows, max_rows, rows_pad, num_ctas, block_k, num_warps
):
    config = _select_hc_mix_config(num_rows, (12, 0), 188)
    if max_rows is None:
        assert config is None
        return
    assert config is not None
    assert config.max_rows == max_rows
    assert config.rows_pad == rows_pad
    assert config.num_ctas == num_ctas
    assert config.block_k == block_k
    assert config.num_warps == num_warps


def test_sm120_mix_bucket_excludes_mid_row_counts():
    # No GPU needed: _select_hc_mix_config is pure (capability and sm_count
    # are arguments). Pins S11's decision so nobody silently re-widens the
    # bucket: on 188-SM SM120 parts the 80-CTA persistent config lost to
    # torch.compile by 18-42% at 24/32/48/64 rows (measured 2026-09-22 on
    # RTX PRO 6000 Blackwell Max-Q). Rows 17-64 must fall through to the
    # compiled path.
    for rows in (_SM120_FUSED_MIX_MAX_ROWS + 1, 24, 32, 48, 64):
        assert _select_hc_mix_config(rows, (12, 0), 188) is None
    for rows in (1, 8, _SM120_FUSED_MIX_MAX_ROWS):
        assert _select_hc_mix_config(rows, (12, 0), 188) is not None


def test_hc_mix_dispatch_keeps_other_devices_unchanged():
    config = _select_hc_mix_config(16, (10, 0), 148)
    assert config is not None
    assert config.rows_pad == _FUSED_MIX_MAX_ROWS
    assert config.num_ctas == 148
    assert config.block_k == 256
    assert config.num_warps == 8
    assert _select_hc_mix_config(17, (10, 0), 148) is None
    assert _select_hc_mix_config(65, (12, 0), 188) is None


def test_hc_mix_constexpr_dims_are_sm120_scoped():
    runtime_signature = inspect.signature(_hc_mix_persistent_kernel.fn)
    sm120_signature = inspect.signature(_hc_mix_persistent_kernel_sm120.fn)
    for name in ("K", "LOWRANK", "HS"):
        assert runtime_signature.parameters[name].annotation is inspect.Parameter.empty
        assert (
            sm120_signature.parameters[name].annotation is not inspect.Parameter.empty
        )


def test_hc_mix_device_config_is_cached(monkeypatch):
    calls = []

    class Props:
        major = 12
        minor = 0
        multi_processor_count = 188

    def get_device_properties(device):
        calls.append(device)
        return Props()

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties)
    _get_hc_mix_config.cache_clear()
    try:
        device = torch.device("cuda:0")
        first = _get_hc_mix_config(1, device)
        second = _get_hc_mix_config(1, device)
        assert first is second
        assert calls == [device]
    finally:
        _get_hc_mix_config.cache_clear()


@pytest.mark.parametrize("num_tokens", [1, 4, 16, 32])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="hc_mix_splitk's split-K epilogue GEMMs are tcgen05 (sm_100 family) only",
)
def test_hc_mix_splitk_matches_reference_and_repeats_bitwise(num_tokens):
    """End-to-end values and run-to-run bits of ``hc_mix_splitk``.

    Not a race regression test: it repeats one input and reuses the scratch, so a stale partial would repeat too.
    """
    from sglang.kernels.ops.gemm.hc_mix_splitk import hc_mix, permute_pad_up_weight

    x, w_down, w_up = _make_inputs(num_tokens, torch.bfloat16)
    w_up_p = permute_pad_up_weight(w_up, HC_COUNT)
    out = hc_mix(x, w_down, w_up_p, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(
        out.to(torch.float64), ref, **_TOLERANCES[torch.bfloat16]
    )
    for _ in range(3):
        assert torch.equal(hc_mix(x, w_down, w_up_p, HC_COUNT, HIDDEN_SIZE), out)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the split-K epilogue GEMM is tcgen05 (sm_100 family) only",
)
def test_splitk_dense_silu_serves_a_raised_max_m():
    """Above the default M bound only with a caller's ``max_m``."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
        run_splitk_dense_silu,
        validate_tactic,
    )

    m, n, k, scale = 64, LOWRANK, HC_COUNT * HIDDEN_SIZE, 1.0 / HC_COUNT
    x, w_down, _ = _make_inputs(m, torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    tactic = SplitKTactic(mma_m=64, mma_n=16, split_k=8, ab_stages=8)
    with pytest.raises(ValueError, match="M <= 32"):
        validate_tactic(tactic, m, n, k)
    validate_tactic(tactic, m, n, k, max_m=m)
    with pytest.raises(ValueError, match="M <= 32"):
        run_splitk_dense_silu(x, w_down.T, out, True, tactic, scale)
    run_splitk_dense_silu(x, w_down.T, out, True, tactic, scale, max_m=m)
    ref = F.silu(scale * (x.to(torch.float64) @ w_down.T.to(torch.float64)))
    torch.testing.assert_close(
        out.to(torch.float64), ref, **_TOLERANCES[torch.bfloat16]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
