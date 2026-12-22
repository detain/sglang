"""Validated sparse GQA operators migrated from the QSA reference branch.

``qsa_sparse_decode_triton`` is the package-independent decode path: it maps
logical QSA selections through ``req_to_token`` and reads the paged KV pool
directly, avoiding both the packed scratch copy and a flash-attn dependency.
"""

import logging
from functools import lru_cache
from typing import Literal, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.utils import is_sm120_supported, is_sm121

logger = logging.getLogger(__name__)

_FP8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2,
)


def is_fp8_kv_dtype(dtype: torch.dtype) -> bool:
    return dtype in _FP8_DTYPES


def _validate_sparse_gqa_dtypes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    """Return whether K/V are FP8 after validating the QSA compute contract."""

    if k.dtype != v.dtype:
        raise ValueError(f"QSA K/V dtypes must match, got {k.dtype} and {v.dtype}")
    is_fp8 = is_fp8_kv_dtype(k.dtype)
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"QSA expects BF16/FP16 queries, got {q.dtype}")
    if not is_fp8 and k.dtype != q.dtype:
        raise ValueError(
            f"QSA K/V must match query dtype {q.dtype} or use FP8, got {k.dtype}"
        )
    return is_fp8


def _unit_scale(scale: Optional[float]) -> float:
    return 1.0 if scale is None else float(scale)


_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
# The lowest measured ordinary point is 8192 rows. The chunk sweep reached its
# crossover at 512 rows for one request.
_SM120_PREFILL_MIN_ORDINARY_ROWS = 8192
_SM120_PREFILL_MIN_CHUNK_ROWS = 512
_SM120_PREFILL_TOPK = 2051
_SM120_PREFILL_SMS = frozenset({188})
_QSA_PREFILL_GEOMETRIES = {"auto", "table", "tuned"}


class _PrefillConfig(NamedTuple):
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int


# These tuples were validated at head dimension 256, the only head dimension
# served by these kernels.
_SM120_PREFILL_CONFIGS = {
    6: _PrefillConfig(8, 16, 4, 3),
    12: _PrefillConfig(16, 16, 2, 3),
}
if any(
    config.block_m < group_size for group_size, config in _SM120_PREFILL_CONFIGS.items()
):
    raise ValueError("_SM120_PREFILL_CONFIGS drops query heads")


@lru_cache
def _get_prefill_device_configs(device_index: int):
    """Cache the device-name lookup used by the H20/L20 table."""
    device_name = torch.cuda.get_device_name(device_index)
    return _H20_CONFIGS if "H20" in device_name else _L20_CONFIGS


def _get_best_config(total_q: int, device_index: Optional[int] = None):
    if is_batch_invariant_mode_enabled():
        return (32, 4, 2)
    if device_index is None:
        device_index = torch.cuda.current_device()
    table = _get_prefill_device_configs(device_index)
    return next(cfg for limit, cfg in table if total_q <= limit)


def _get_table_prefill_config(
    total_q: int, group_size: int, device_index: Optional[int] = None
) -> _PrefillConfig:
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q, device_index)
    return _PrefillConfig(block_m, block_n, warps, stages)


@lru_cache
def _sm120_multiprocessor_count(device_index: int) -> int:
    try:
        return torch.cuda.get_device_properties(device_index).multi_processor_count
    except Exception as exc:
        logger.warning(
            "QSA prefill tuning disabled; device properties unavailable (%s)", exc
        )
        return 0


@lru_cache(maxsize=1)
def _triton_supports_sm120_prefill() -> bool:
    # The pinned torch package ships a 3.7.x Triton. The tuned family was
    # measured on 3.7.1, and a 3.6.0 spot check compiled and ran the 8-row dot.
    # Older versions use the device table because this path lacks coverage.
    try:
        from packaging.version import Version

        supported = Version(Version(triton.__version__).base_version) >= Version("3.7")
    except Exception as exc:
        logger.warning(
            "QSA prefill tuning disabled; Triton version %r did not parse (%s)",
            getattr(triton, "__version__", None),
            exc,
        )
        return False
    if not supported:
        logger.info(
            "QSA prefill tuning disabled on Triton %s; the tested floor is 3.7",
            triton.__version__,
        )
    return supported


def _qsa_prefill_geometry() -> str:
    """Read the QSA sparse prefill geometry override."""
    geometry = envs.SGLANG_QSA_PREFILL_GEOMETRY.get().strip().lower()
    if geometry not in _QSA_PREFILL_GEOMETRIES:
        choices = ", ".join(sorted(_QSA_PREFILL_GEOMETRIES))
        raise ValueError(
            f"SGLANG_QSA_PREFILL_GEOMETRY must be one of {choices}; got {geometry!r}"
        )
    return geometry


_QSA_CHUNK_PREFILL_KV_SOURCES = {"auto", "packed", "paged"}


@lru_cache(maxsize=1)
def _resolve_chunk_prefill_kv_source() -> str:
    """Read the QSA chunked-prefill KV source, resolving ``auto``.

    Cached so a boot log names the live path once per process; callers that
    flip the env var (tests) must call ``cache_clear`` to re-resolve.
    """
    source = envs.SGLANG_QSA_CHUNK_PREFILL_KV_SOURCE.get().strip().lower()
    if source not in _QSA_CHUNK_PREFILL_KV_SOURCES:
        choices = ", ".join(sorted(_QSA_CHUNK_PREFILL_KV_SOURCES))
        raise ValueError(
            f"SGLANG_QSA_CHUNK_PREFILL_KV_SOURCE must be one of {choices}; "
            f"got {source!r}"
        )
    # The paged kernel is unproven end-to-end; auto must not activate it yet.
    resolved = "packed" if source == "auto" else source
    logger.info(
        "SGLANG_QSA_CHUNK_PREFILL_KV_SOURCE=%s; using the %s chunked-prefill "
        "KV source for this process",
        source,
        resolved,
    )
    return resolved


def _get_prefill_config(
    total_q: int,
    group_size: int,
    num_requests: int,
    head_dim: int,
    *,
    kernel: Literal["ordinary", "chunk"],
    topk: int,
    num_kv_heads: int,
    max_q: int,
) -> _PrefillConfig:
    geometry = _qsa_prefill_geometry()
    device_index = torch.cuda.current_device()
    request_count = max(1, num_requests)
    kv_head_eligible = (group_size == 6 and num_kv_heads == 1) or (
        group_size == 12 and num_kv_heads in (1, 2)
    )
    workload_eligible = (
        topk == _SM120_PREFILL_TOPK
        and kv_head_eligible
        and (
            (kernel == "ordinary" and total_q >= _SM120_PREFILL_MIN_ORDINARY_ROWS)
            or (
                kernel == "chunk"
                and total_q >= _SM120_PREFILL_MIN_CHUNK_ROWS * request_count
                and max_q * request_count <= 2 * total_q
            )
        )
    )
    # GB10 (sm_121) shares the capability major but has not been measured for
    # these launch configurations, so it keeps the device-table selection.
    # The auto path admits the measured 188-SM configuration. The tuned
    # override skips that device allowlist so another SM120 part can be timed;
    # the measured workload, architecture, and compiler gates still apply.
    if (
        geometry != "table"
        and is_sm120_supported()
        and not is_sm121()
        and _triton_supports_sm120_prefill()
        and head_dim == 256
        and group_size in _SM120_PREFILL_CONFIGS
        and workload_eligible
        and (
            geometry == "tuned"
            or _sm120_multiprocessor_count(device_index) in _SM120_PREFILL_SMS
        )
    ):
        return _SM120_PREFILL_CONFIGS[group_size]
    return _get_table_prefill_config(total_q, group_size, device_index)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        # The upper bound keeps a selected index inside this request's slice
        # of the packed K/V, so a too-large index cannot read the next
        # request's keys or run off the end of the buffer for the last one.
        valid = (token >= 0) & (token < seq_end - seq_start)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        if KV_IS_FP8:
            # Triton does not support the BF16/FP16 x FP8 dot used by QSA.
            # Widen cached K/V on load; bandwidth remains FP8 while MMA stays
            # in the model dtype. Per-layer scales reconstruct calibrated KV.
            keys = keys.to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys)
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
        block_max = tl.max(scores, axis=1)
        next_max = tl.where(has_values, tl.maximum(max_value, block_max), max_value)
        alpha = tl.where(has_values, tl.math.exp2(max_value - next_max), 1.0)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = tl.where(
        normalizer[:, None] > 0,
        accumulator / normalizer[:, None],
        0.0,
    )
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(
    q,
    k,
    v,
    max_seqlen_k,
    indices,
    cu_seqlens,
    scale,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
):
    kv_is_fp8 = _validate_sparse_gqa_dtypes(q, k, v)
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m, block_n, warps, stages = _get_prefill_config(
        total_q,
        group_size,
        cu_seqlens.shape[0] - 1,
        head_dim,
        kernel="ordinary",
        topk=indices.shape[-1],
        num_kv_heads=num_kv_heads,
        max_q=max_seqlen_k,
    )
    out = torch.empty_like(q)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=kv_is_fp8,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    lse,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sl_m: tl.constexpr,
    sl_h: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    SLOT_INDICES: tl.constexpr,
):
    """One query row x one KV head group over its ``topk`` selected tokens.

    ``indices`` hold positions relative to row ``cu_k[batch]`` of ``k``/``v``
    (a packed context), or, with ``SLOT_INDICES``, rows of ``k``/``v`` itself
    (KV-pool slots; ``cu_k`` is unused)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if SLOT_INDICES:
        k_start = 0
    else:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        # Same bound as the non-chunked kernel: kv_len is this request's
        # packed K/V length, so an index at or past it is another request's.
        valid = (token >= 0) & (token < kv_len)
        if SLOT_INDICES:
            # Upstream fold: 64-bit -- slot * sk_n overflows int32 on a pool
            # of a few M tokens.
            token = token.to(tl.int64)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        if KV_IS_FP8:
            keys = keys.to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys)
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
        block_max = tl.max(scores, axis=1)
        next_max = tl.where(has_values, tl.maximum(max_value, block_max), max_value)
        alpha = tl.where(has_values, tl.math.exp2(max_value - next_max), 1.0)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_tokens = normalizer > 0
    output = tl.where(
        has_tokens[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0),
        0.0,
    )
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )
    if RETURN_LSE:
        row_lse = tl.where(
            has_tokens,
            (max_value + tl.log2(normalizer)) * 0.6931471805599453,
            -float("inf"),
        )
        tl.store(
            lse + query * sl_m + (group * GROUP_SIZE + offs_h) * sl_h,
            row_lse,
            mask=offs_h < GROUP_SIZE,
        )


# SR0 varies per batch for the KV-shard scratch slot table; do not recompile on it.
@triton.jit(do_not_specialize=["TOTAL_K", "BS", "SR0"])
def _pack_qsa_prefill_kv(
    k,
    v,
    packed_k,
    packed_v,
    req_to_token,
    req_indices,
    cu_k,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SR0,
    SR1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TOTAL_K,
    BS,
    COMPACT: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    if COMPACT:
        valid = token < TOTAL_K
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = lo + BS
        steps = BS
        while steps > 0:
            mid = (lo + hi + 1) // 2
            start = tl.load(cu_k + mid).to(tl.int64)
            after = token >= start
            lo = tl.where(after, mid, lo)
            hi = tl.where(after, hi, mid - 1)
            steps = steps // 2
        start = tl.load(cu_k + lo, valid, 0).to(tl.int64)
        req = tl.load(req_indices + lo, valid, 0).to(tl.int64)
        token = token - start
        dst = offsets
    else:
        batch = tl.program_id(1)
        start = tl.load(cu_k + batch).to(tl.int64)
        end = tl.load(cu_k + batch + 1).to(tl.int64)
        valid = token < end - start
        req = tl.load(req_indices + batch).to(tl.int64)
        dst = start * HEADS * DIM + offsets
    head = offsets // DIM % HEADS
    dim = offsets % DIM
    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)
    keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)
    values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)
    tl.store(packed_k + dst, keys, valid)
    tl.store(packed_v + dst, values, valid)


def qsa_pack_prefill_kv_bytes(
    *, total_k: int, heads: int, dim: int, dtype: torch.dtype
) -> int:
    """Bytes ``pack_qsa_prefill_kv`` materialises for one call.

    Kept next to the allocation so the memory gate that precedes it and the OOM
    message that follows it cannot drift from what is actually reserved: two
    ``(total_k, heads, dim)`` tensors in ``dtype`` (K and V).
    """
    return int(total_k) * int(heads) * int(dim) * dtype.itemsize * 2


def pack_qsa_prefill_kv(
    *, k, v, req_to_token, req_indices, cu_k, total_k, max_k, output_dtype=None
):
    heads, dim = k.shape[1:]
    packed_k = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device
    )
    packed_v = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or v.dtype, device=v.device
    )
    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)
    compact = (
        max_k * batch_size > 2 * total_k and blocks_per_request * batch_size >= 4096
    )
    grid = (
        (triton.cdiv(total_k * heads * dim, 1024),)
        if compact
        else (blocks_per_request, batch_size)
    )
    _pack_qsa_prefill_kv[grid](
        k,
        v,
        packed_k,
        packed_v,
        req_to_token,
        req_indices,
        cu_k,
        *k.stride(),
        *v.stride(),
        *req_to_token.stride(),
        HEADS=heads,
        DIM=dim,
        BLOCK=1024,
        TOTAL_K=total_k,
        BS=batch_size,
        COMPACT=compact,
    )
    return packed_k, packed_v


def sparse_gqa_fwd_interface_triton_ck(
    q,
    k,
    v,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    # max_q is the host-side bound on per-request query length used for the
    # launch grid. A per-layer device read (.item()) is a pipeline drain; the
    # backend already knows the value from forward_batch.extend_seq_lens_cpu,
    # so callers should pass it here instead of letting this function sync.
    *,
    max_q: Optional[int] = None,
):
    k, v = k.contiguous(), v.contiguous()
    kv_is_fp8 = _validate_sparse_gqa_dtypes(q, k, v)
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Fallback: the caller did not supply the host-side bound, so pay the
        # device read. Every in-tree caller should pass max_q; this branch
        # exists for out-of-tree callers and tests.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m, block_n, warps, stages = _get_prefill_config(
        total_q,
        group_size,
        cu_q.shape[0] - 1,
        head_dim,
        kernel="chunk",
        topk=indices.shape[-1],
        num_kv_heads=num_kv_heads,
        max_q=max_q,
    )
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        0,
        0,
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=kv_is_fp8,
        RETURN_LSE=False,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def sparse_gqa_packed_decode_triton(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Run one packed sparse-attention row per request without a host sync.

    Reuses the chunk-prefill kernel at a fixed query length of one, so graph
    capture never hits the ``.item()`` that the general interface needs to
    derive ``max_q``.
    """

    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(1, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        # The kernel gained per-tensor K/V descale slots after `scale` when
        # FP8-pool support landed. The only in-tree caller (the HIP FA-varlen
        # decode path in qwen_sparse_attn_backend) feeds packed scratch that
        # was already dequantized with the real scales, and QSA stores unscaled
        # K/V for direct callers, so both descales are unit here.
        _unit_scale(None),
        _unit_scale(None),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        0,
        0,
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=is_fp8_kv_dtype(k.dtype),
        RETURN_LSE=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill_paged(
    q,
    k,
    v,
    out,
    req_to_token,
    req_idx,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
):
    """Chunk-prefill attention reading K/V directly from the paged pool.

    Identical math to ``_sparse_gqa_chunk_prefill``; only the K/V addressing
    differs.  The packed kernel walks a densified buffer at row
    ``k_start + token``; this kernel resolves each selected token through the
    per-token slot table, ``slot = req_to_token[req_idx[batch], token]``, and
    reads ``k[slot]`` / ``v[slot]`` from the live pool, so no full-context
    gather is materialised.  ``req_to_token`` is a per-TOKEN table
    (``memory_pool.ReqToTokenPool.req_to_token``), not a page table: there is
    deliberately no page arithmetic here.  ``cu_k`` keeps its packed meaning
    for signature parity but is not dereferenced -- the slot table replaces
    the packed row base.
    """
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    # int64: the physical slot times the pool row stride passes 2**31 once the
    # pool holds more slots than 2**31 / stride, and Triton keeps the whole
    # offset expression in the width of its operands (same hazard documented
    # in ``_qsa_sparse_decode``).
    request_offset = tl.load(req_idx + batch).to(tl.int64) * sr_m
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        # Same bound as the packed kernel: kv_len is this request's logical
        # sequence length, so an index at or past it is not this request's.
        valid = (token >= 0) & (token < kv_len)
        logical_offset = tl.where(valid, token, 0).to(tl.int64) * sr_n
        slots = tl.load(
            req_to_token + request_offset + logical_offset,
            mask=valid,
            other=0,
        ).to(tl.int64)
        keys = tl.load(
            k_base + slots[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        if KV_IS_FP8:
            keys = keys.to(q_values.dtype)
        values = tl.load(
            v_base + slots[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys)
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
        block_max = tl.max(scores, axis=1)
        next_max = tl.where(has_values, tl.maximum(max_value, block_max), max_value)
        alpha = tl.where(has_values, tl.math.exp2(max_value - next_max), 1.0)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = tl.where(
        normalizer[:, None] > 0,
        accumulator / normalizer[:, None],
        0.0,
    )
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton_paged(
    q,
    k_buffer,
    v_buffer,
    req_to_token,
    req_idx,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    # Same host-side launch bound as sparse_gqa_fwd_interface_triton_ck: the
    # backend knows max_q from extend_seq_lens_cpu; passing it avoids the
    # per-layer device read in the fallback branch.
    *,
    max_q: Optional[int] = None,
):
    """Paged chunk-prefill entry point (exact oracle: the packed ``_ck`` path).

    ``k_buffer``/``v_buffer`` are the live token-to-KV pool tensors for this
    layer (``[num_slots, num_kv_heads, head_dim]``), read through
    ``req_to_token`` (2-D int32 per-token slot table) via the per-request
    ``req_idx`` vector (request-pool row index per batch entry).  No
    densification happens here -- that is the whole point of this path.
    """
    k, v = k_buffer.contiguous(), v_buffer.contiguous()
    kv_is_fp8 = _validate_sparse_gqa_dtypes(q, k, v)
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Fallback mirrors the packed wrapper: pay the device read only for
        # callers that cannot supply the host-side bound.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m, block_n, warps, stages = _get_prefill_config(
        total_q,
        group_size,
        cu_q.shape[0] - 1,
        head_dim,
        kernel="chunk",
        topk=indices.shape[-1],
        num_kv_heads=num_kv_heads,
        max_q=max_q,
    )
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill_paged[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        req_to_token,
        req_idx,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        req_to_token.stride(0),
        req_to_token.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=kv_is_fp8,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def sparse_gqa_packed_decode_with_lse_triton(
    q, k, v, indices, scale
) -> tuple[torch.Tensor, torch.Tensor]:
    """Owner-local sparse decode returning FP32 normalized O and natural-log LSE."""

    if not q.is_cuda:
        raise ValueError("production owner sparse attention requires CUDA tensors")
    k, v, indices = k.contiguous(), v.contiguous(), indices.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    cu_q = torch.arange(total_q + 1, dtype=torch.int32, device=q.device)
    cu_k = torch.zeros(total_q + 1, dtype=torch.int32, device=q.device)
    # Indices are pool slots (bounds-checked by the owner caller), so the
    # kernel's index bound must be the pool size; max() with topk keeps its
    # causal clamp from cutting index columns when the pool is smaller.
    kv_lens = torch.full(
        (total_q,),
        max(k.shape[0], indices.shape[-1]),
        dtype=torch.int32,
        device=q.device,
    )
    _sparse_gqa_chunk_prefill[(1, total_q * num_kv_heads)](
        q,
        k,
        v,
        out,
        lse,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        # Unit descales: owner K/V is stored unscaled, as for the packed decode.
        _unit_scale(None),
        _unit_scale(None),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=is_fp8_kv_dtype(k.dtype),
        RETURN_LSE=True,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _resolve_prefill_slots(
    indices,
    slots,
    cu_q,
    slot_table,
    slot_rows,
    topk,
    si_m,
    ss_m,
    st_m,
    BLOCK: tl.constexpr,
):
    """``slots[row, j] = slot_table[entry % slot_rows, indices[row, j]]``, -1
    where the index is; one program per query row of an entry."""
    entry = tl.program_id(1)
    q_start = tl.load(cu_q + entry)
    row = q_start + tl.program_id(0)
    if row >= tl.load(cu_q + entry + 1):
        return
    row = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    token = tl.load(indices + row * si_m + cols, mask=cols < topk, other=-1)
    valid = token >= 0
    table_row = slot_table + (entry % slot_rows).to(tl.int64) * st_m
    slot = tl.load(table_row + token, mask=valid, other=-1)
    tl.store(slots + row * ss_m + cols, slot, mask=cols < topk)


def sparse_gqa_paged_prefill_triton(
    q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
):
    """Chunk-prefill sparse attention that reads K/V in place from the KV pool.

    Same entry geometry as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_q`` and
    ``kv_lens`` per entry, ``indices`` are logical positions of the entry's
    request), but no packed copy of each request's context: entry ``e``'s
    position ``t`` is read from pool slot
    ``slot_table[e % slot_table.shape[0], t]``. Prefill CP passes two entries
    per request (zigzag prev blocks, then next blocks) over one table row per
    request. ``max_q`` is the longest entry's query count, from host lengths.
    The selected tokens, the current chunk's included, must already be in the
    pool.

    The slots are resolved in a pass of their own: looking them up inside the
    attention loop puts a second dependent load in front of every K/V load and
    made the kernel 1.5x slower."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    if total_q == 0 or num_entries == 0:
        return out
    indices = indices[:total_q]
    topk = indices.shape[-1]
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert slot_table.stride(-1) == 1
    slots = torch.empty((total_q, topk), dtype=slot_table.dtype, device=indices.device)
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        slots,
        cu_q,
        slot_table,
        slot_table.shape[0],
        topk,
        indices.stride(0),
        slots.stride(0),
        slot_table.stride(0),
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    _sparse_gqa_chunk_prefill[(max_q, num_entries * num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        slots,
        cu_q,
        cu_q,
        kv_lens,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        slots.stride(0),
        0,
        slots.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=True,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _qsa_sparse_decode(
    q,
    k,
    v,
    out,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    si_m: tl.constexpr,
    si_n: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.load(req_indices + row)
    seq_len = tl.load(seq_lens + row)

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + row * sq_m
        + (kv_head * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, topk, BLOCK_N):
        cols = start + offs_n
        logical = tl.load(
            indices + row * si_m + cols * si_n,
            mask=cols < topk,
            other=-1,
        )
        valid = (cols < topk) & (logical >= 0) & (logical < seq_len)
        # int64: a physical slot times the KV row stride passes 2**31 once the
        # pool holds more slots than 2**31 / stride, and Triton keeps the whole
        # offset expression in the width of its operands.
        request_offset = req.to(tl.int64) * sr_m
        logical_offset = tl.where(valid, logical, 0).to(tl.int64) * sr_n
        slots = tl.load(
            req_to_token + request_offset + logical_offset,
            mask=valid,
            other=0,
        ).to(tl.int64)
        keys = tl.load(
            k + slots[None, :] * sk_n + kv_head * sk_h + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v + slots[:, None] * sv_n + kv_head * sv_h + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            # Triton does not support the BF16 x FP8 dot; widen on load and
            # reconstruct calibrated KV with the per-layer descales.
            keys = keys.to(q_values.dtype)
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys) * scale * 1.4426950408889634
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
        block_max = tl.max(scores, axis=1)
        next_max = tl.where(has_values, tl.maximum(max_value, block_max), max_value)
        alpha = tl.where(has_values, tl.math.exp2(max_value - next_max), 1.0)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                accumulator * alpha[:, None],
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    output = tl.where(
        normalizer[:, None] > 0,
        accumulator / normalizer[:, None],
        0.0,
    )
    tl.store(
        out
        + row * so_m
        + (kv_head * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


@triton.jit
def _qsa_sparse_decode_splitk(
    q,
    k,
    v,
    partial_out,
    partial_lse,
    counters,
    out,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    sp_r: tl.constexpr,
    sp_k: tl.constexpr,
    sp_s: tl.constexpr,
    sp_h: tl.constexpr,
    sp_d: tl.constexpr,
    sl_r: tl.constexpr,
    sl_k: tl.constexpr,
    sl_s: tl.constexpr,
    sl_h: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    si_m: tl.constexpr,
    si_n: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
    TOKENS_PER_SPLIT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    req = tl.load(req_indices + row)
    seq_len = tl.load(seq_lens + row)

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + row * sq_m
        + (kv_head * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    split_start = split * TOKENS_PER_SPLIT
    for offset in range(0, TOKENS_PER_SPLIT, BLOCK_N):
        cols = split_start + offset + offs_n
        logical = tl.load(
            indices + row * si_m + cols * si_n,
            mask=cols < topk,
            other=-1,
        )
        valid = (cols < topk) & (logical >= 0) & (logical < seq_len)
        # int64: a physical slot times the KV row stride passes 2**31 once the
        # pool holds more slots than 2**31 / stride, and Triton keeps the whole
        # offset expression in the width of its operands.
        request_offset = req.to(tl.int64) * sr_m
        logical_offset = tl.where(valid, logical, 0).to(tl.int64) * sr_n
        slots = tl.load(
            req_to_token + request_offset + logical_offset,
            mask=valid,
            other=0,
        ).to(tl.int64)
        keys = tl.load(
            k + slots[None, :] * sk_n + kv_head * sk_h + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v + slots[:, None] * sv_n + kv_head * sv_h + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            # Triton does not support the BF16 x FP8 dot; widen on load and
            # reconstruct calibrated KV with the per-layer descales.
            keys = keys.to(q_values.dtype)
            values = values.to(q_values.dtype)
        # Scaling Q first rounds log2(e) into BF16 and increases error.
        scores = tl.dot(q_values, keys) * scale * 1.4426950408889634
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
        block_max = tl.max(scores, axis=1)
        next_max = tl.where(has_values, tl.maximum(max_value, block_max), max_value)
        alpha = tl.where(has_values, tl.math.exp2(max_value - next_max), 1.0)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                accumulator * alpha[:, None],
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    partial = tl.where(
        normalizer[:, None] > 0,
        accumulator / normalizer[:, None],
        0.0,
    )
    lse = tl.where(
        normalizer > 0,
        max_value + tl.math.log2(normalizer),
        -float("inf"),
    )
    partial_offset = (
        row * sp_r
        + kv_head * sp_k
        + split * sp_s
        + offs_h[:, None] * sp_h
        + offs_d[None, :] * sp_d
    )
    tl.store(
        partial_out + partial_offset,
        partial,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )
    tl.store(
        partial_lse + row * sl_r + kv_head * sl_k + split * sl_s + offs_h * sl_h,
        lse,
        mask=offs_h < GROUP_SIZE,
    )

    tl.debug_barrier()
    counter = counters + row * tl.num_programs(1) + kv_head
    ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    if ticket == NUM_SPLITS - 1:
        max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
        lse_base = row * sl_r + kv_head * sl_k + offs_h * sl_h
        for partial_split in range(NUM_SPLITS):
            split_lse = tl.load(
                partial_lse + lse_base + partial_split * sl_s,
                mask=offs_h < GROUP_SIZE,
                other=-float("inf"),
                cache_modifier=".cg",
            )
            max_value = tl.maximum(max_value, split_lse)

        normalizer = tl.zeros([BLOCK_M], tl.float32)
        accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
        partial_base = (
            row * sp_r
            + kv_head * sp_k
            + offs_h[:, None] * sp_h
            + offs_d[None, :] * sp_d
        )
        for partial_split in range(NUM_SPLITS):
            split_lse = tl.load(
                partial_lse + lse_base + partial_split * sl_s,
                mask=offs_h < GROUP_SIZE,
                other=-float("inf"),
                cache_modifier=".cg",
            )
            weight = tl.where(
                split_lse > -float("inf"),
                tl.math.exp2(split_lse - max_value),
                0.0,
            )
            partial = tl.load(
                partial_out + partial_base + partial_split * sp_s,
                mask=(offs_h < GROUP_SIZE)[:, None],
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
            accumulator += weight[:, None] * partial
            normalizer += weight

        output = tl.where(
            normalizer[:, None] > 0,
            accumulator / normalizer[:, None],
            0.0,
        )
        tl.store(
            out
            + row * so_m
            + (kv_head * GROUP_SIZE + offs_h[:, None]) * so_h
            + offs_d[None, :] * so_d,
            output,
            mask=(offs_h < GROUP_SIZE)[:, None],
        )
        tl.atomic_xchg(counter, 0, sem="release", scope="gpu")


def _qsa_sparse_decode_num_splits(rows: int) -> int:
    return 16 if rows <= 1 else 8 if rows <= 8 else 4 if rows <= 16 else 1


def qsa_sparse_decode_triton(
    q,
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    scale,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
):
    """Sparse GQA decode over logical token indices and the live paged KV pool.

    All rows, including CUDA-graph padding rows, are launched uniformly. A row
    with no valid selected token returns zero without dereferencing the request
    table or KV cache through an invalid logical index.

    ``k``/``v`` may be an FP8 pool; ``k_scale``/``v_scale`` are the per-layer
    descales reconstructing calibrated KV, defaulting to ``1.0`` for pools
    written without scaling.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k and v must be rank-3 tensors")
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA Triton decode requires BF16 queries")
    if k.dtype != v.dtype:
        raise ValueError(f"QSA K/V dtypes must match, got {k.dtype} and {v.dtype}")
    kv_is_fp8 = is_fp8_kv_dtype(k.dtype)
    if not kv_is_fp8 and k.dtype != q.dtype:
        raise ValueError(
            f"QSA Triton decode requires BF16 or FP8 K/V tensors, got {k.dtype}"
        )
    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("QSA Triton decode requires CUDA Q/K/V tensors")
    rows, num_q_heads, head_dim = q.shape
    if head_dim not in (128, 256):
        raise ValueError(
            f"QSA Triton decode supports head_dim 128 or 256, got {head_dim}"
        )
    if k.shape != v.shape or k.shape[2] != head_dim:
        raise ValueError("QSA Triton decode requires matching K/V cache shapes")
    num_kv_heads = k.shape[1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("QSA query heads must be divisible by KV heads")
    if indices.ndim != 2 or indices.shape[0] != rows:
        raise ValueError("QSA decode indices must be [query_rows, topk]")
    if req_to_token.ndim != 2:
        raise ValueError("QSA req_to_token must be rank 2")
    if req_indices.numel() != rows or seq_lens.numel() != rows:
        raise ValueError(
            "QSA request indices and sequence lengths must match query rows"
        )
    if not all(
        tensor.is_cuda for tensor in (req_to_token, req_indices, indices, seq_lens)
    ):
        raise ValueError("QSA decode metadata must be CUDA tensors")

    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n = 64
    out = torch.empty_like(q)
    num_splits = _qsa_sparse_decode_num_splits(rows)
    if num_splits > 1:
        partial_size = rows * num_kv_heads * num_splits * group_size * head_dim
        lse_size = rows * num_kv_heads * num_splits * group_size
        workspace = torch.empty(
            partial_size + lse_size, dtype=torch.float32, device=q.device
        )
        # Capture the zeroing operation so every eager launch and graph replay
        # starts a fresh reduction generation. This also keeps counter storage
        # scoped to its call or graph pool instead of retaining stream handles.
        counters = torch.zeros(rows * num_kv_heads, dtype=torch.int32, device=q.device)
        partial_out = workspace[:partial_size].view(
            rows, num_kv_heads, num_splits, group_size, head_dim
        )
        partial_lse = workspace[partial_size : partial_size + lse_size].view(
            rows, num_kv_heads, num_splits, group_size
        )
        tokens_per_split = (
            triton.cdiv(triton.cdiv(indices.shape[1], num_splits), block_n) * block_n
        )
        _qsa_sparse_decode_splitk[(rows, num_kv_heads, num_splits)](
            q,
            k,
            v,
            partial_out,
            partial_lse,
            counters,
            out,
            req_to_token,
            req_indices,
            indices,
            seq_lens,
            scale,
            _unit_scale(k_scale),
            _unit_scale(v_scale),
            indices.shape[1],
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_out.stride(4),
            partial_lse.stride(0),
            partial_lse.stride(1),
            partial_lse.stride(2),
            partial_lse.stride(3),
            req_to_token.stride(0),
            req_to_token.stride(1),
            indices.stride(0),
            indices.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            KV_IS_FP8=kv_is_fp8,
            TOKENS_PER_SPLIT=tokens_per_split,
            NUM_SPLITS=num_splits,
            num_warps=8,
            num_stages=2,
        )
        return out

    _qsa_sparse_decode[(rows, num_kv_heads)](
        q,
        k,
        v,
        out,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        scale,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        indices.shape[1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        req_to_token.stride(0),
        req_to_token.stride(1),
        indices.stride(0),
        indices.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=kv_is_fp8,
        num_warps=8,
        num_stages=2,
    )
    return out


@triton.jit
def _fa2_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    k_scale,
    v_scale,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    DEQUANTIZE_FP8: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch).to(tl.int64)
    pack_start = tl.load(cu_k + batch).to(tl.int64)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0).to(tl.int64),
        mask=valid,
        other=0,
    )
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch may be allocated in the query dtype,
    # so an FP8 pool is read as fp8 and stored as bf16. A calibrated FP8 pool
    # carries per-tensor k/v descales that reconstruct the true values; the
    # backend passes 1.0 when the pool was written without scaling, which keeps
    # this a plain cast. Zero-filled pad rows load 0.0, and 0.0 stays 0.0 under
    # the descale, so the page-aligned layout is unaffected.
    k_values = tl.load(k + src, mask=load_mask, other=0.0)
    v_values = tl.load(v + src, mask=load_mask, other=0.0)
    if DEQUANTIZE_FP8:
        k_values = k_values.to(tl.float32) * k_scale
        v_values = v_values.to(tl.float32) * v_scale
    out_dtype = out_k.dtype.element_ty
    tl.store(out_k + dst, k_values.to(out_dtype), mask=store_mask)
    tl.store(out_v + dst, v_values.to(out_dtype), mask=store_mask)


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are descaled with ``k_scale``/``v_scale`` and converted while
    gathering. Both scales default to ``1.0``, matching pools written without
    per-tensor scaling.

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    if k.dtype != v.dtype or out_k.dtype != out_v.dtype:
        raise ValueError("QSA compact K/V input and output dtype pairs must match")
    dequantize_fp8 = is_fp8_kv_dtype(k.dtype) and not is_fp8_kv_dtype(out_k.dtype)
    _, heads, dim = k.shape
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        DEQUANTIZE_FP8=dequantize_fp8,
        num_warps=8,
    )


# merge-#8 B5 fold: upstream #55190 (HIP Split-K sparse decode) and #55443
# (SM90 FA3 paged-decode table builder) arrive as DISJOINT new definitions --
# the fork's scale-fold/FP8 gather regions keep their boot-proven form
# (the #55684 FP4 rebuild intersects them and stays un-grafted; the arms are
# env-off: SGLANG_QSA_HIP_SPLITK_DECODE / SGLANG_QSA_FP4_KV_NATIVE_DECODE).
@triton.jit
def _sparse_gqa_decode_split(
    q,
    k,
    v,
    req_to_token,
    row_req,
    indices,
    seq_lens,
    part_out,
    part_lse,
    scale,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    sr_m,
    si_m,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_LEN: tl.constexpr,
):
    """One query row x one KV head group over one split of its selected tokens.

    ``indices`` are logical positions of the row's request (-1 or past
    ``seq_lens[row]`` is not attended); K/V are read in place from the pool
    through ``req_to_token[row_req[row]]``. Writes the split's normalized
    output and its log2-sum-exp for ``_sparse_gqa_decode_combine``."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    seq_len = tl.load(seq_lens + row)
    req = tl.load(row_req + row).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + row * si_m
    slot_row = req_to_token + req * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    split_start = split * SPLIT_LEN
    for start in range(0, SPLIT_LEN, BLOCK_N):
        cols = split_start + start + offs_n
        position = tl.load(idx_row + cols, mask=cols < topk, other=-1)
        valid = (position >= 0) & (position < seq_len)
        slot = tl.load(slot_row + position, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + slot[None, :] * sk_n + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + slot[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        # A split can start with no visible token; keep exp2 away from -inf - -inf.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.math.exp2(max_value - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_tokens = normalizer > 0
    denom = tl.where(has_tokens, normalizer, 1.0)
    lse = tl.where(has_tokens, max_value + tl.math.log2(denom), -float("inf"))
    tl.store(
        part_out + row * sp_m + heads[:, None] * sp_h + split * sp_s + offs_d[None, :],
        accumulator / denom[:, None],
        mask=head_mask[:, None],
    )
    tl.store(part_lse + row * sl_m + heads * sl_h + split, lse, mask=head_mask)


@triton.jit
def _sparse_gqa_decode_combine(
    part_out,
    part_lse,
    out,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    so_m,
    so_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    split_mask = offs_s < NUM_SPLITS
    lse = tl.load(
        part_lse + row * sl_m + head * sl_h + offs_s,
        mask=split_mask,
        other=-float("inf"),
    )
    top = tl.max(lse, 0)
    weights = tl.math.exp2(lse - tl.where(top == -float("inf"), 0.0, top))
    total = tl.sum(weights, 0)
    partial = tl.load(
        part_out + row * sp_m + head * sp_h + offs_s[:, None] * sp_s + offs_d[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    result = tl.sum(partial * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + row * so_m + head * so_h + offs_d, result)


# Programs one split-K decode launch aims for: enough to spread a few rows'
# 2K-token selections over every CU without splitting below one key tile.
_DECODE_SPLIT_TARGET_PROGRAMS = 512


def sparse_gqa_decode_splitk_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    row_req_pool_indices,
    indices,
    seq_lens,
    scale,
    num_splits: Optional[int] = None,
):
    """Sparse GQA decode / verify over KV-pool slots, split over the selection.

    Row ``r`` attends the logical positions ``indices[r]`` of request
    ``row_req_pool_indices[r]`` that are ``>= 0`` and below ``seq_lens[r]``,
    reading K/V in place (no packed copy). The row's selection is split into
    ``num_splits`` chunks whose partial softmax results one combine pass merges,
    so a handful of rows still occupy the whole GPU."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    if rows == 0:
        return out
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert req_to_token.stride(-1) == 1
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    block_n = 64
    num_tiles = triton.cdiv(topk, block_n)
    if num_splits is None:
        num_splits = triton.cdiv(_DECODE_SPLIT_TARGET_PROGRAMS, rows * num_kv_heads)
    num_splits = max(1, min(num_splits, num_tiles))
    tiles_per_split = triton.cdiv(num_tiles, num_splits)
    num_splits = triton.cdiv(num_tiles, tiles_per_split)
    part_out = torch.empty(
        (rows, num_q_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    part_lse = torch.empty(
        (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )
    _sparse_gqa_decode_split[(rows, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        part_out,
        part_lse,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        req_to_token.stride(0),
        indices.stride(0),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SPLIT_LEN=tiles_per_split * block_n,
        num_warps=4,
        num_stages=1,
    )
    _sparse_gqa_decode_combine[(rows, num_q_heads)](
        part_out,
        part_lse,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out


@triton.jit
def _fa3_page_table(
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    page_table,
    cache_seqlens,
    topk,
    width,
    req_stride,
    idx_stride,
    table_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row).to(tl.int64)
    positions = tl.load(
        indices + row.to(tl.int64) * idx_stride + cols, mask=cols < topk, other=-1
    )
    valid = (positions >= 0) & (positions < length)
    valid_i32 = valid.to(tl.int32)
    count = tl.sum(valid_i32, axis=0)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    table_row = page_table + row.to(tl.int64) * table_stride
    tl.store(table_row + tl.cumsum(valid_i32, axis=0) - 1, slots, mask=valid)
    tl.store(
        table_row + cols, tl.zeros_like(slots), mask=(cols >= count) & (cols < width)
    )
    tl.store(cache_seqlens + row, count)


def qwen_sparse_fa3_page_table_triton(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> None:
    """Page table for FA3 paged attention with page size 1 over the KV pool.

    ``indices`` int32 ``[rows, topk]`` holds request-relative positions; entry
    ``p`` of row ``r`` is valid when ``0 <= p < seq_lens[r]``. Row ``r`` of
    ``page_table`` (int32 ``[rows, width >= topk]``) receives the pool slots
    ``req_to_token[req_indices[r], p]`` of its valid entries, compacted in order,
    then zeros up to ``width``; ``cache_seqlens[r]`` (int32) receives the count.
    Unlike the packed path, valid entries need not be contiguous.
    """
    rows, topk = indices.shape
    width = page_table.shape[1]
    assert width >= topk and page_table.stride(1) == 1 and indices.stride(1) == 1
    if rows == 0:
        return
    _fa3_page_table[(rows,)](
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        page_table,
        cache_seqlens,
        topk,
        width,
        req_to_token.stride(0),
        indices.stride(0),
        page_table.stride(0),
        BLOCK=triton.next_power_of_2(width),
        num_warps=8,
    )


__all__ = [
    "is_fp8_kv_dtype",
    "pack_qsa_prefill_kv",
    "qsa_sparse_decode_triton",
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_packed_decode_triton",
    "sparse_gqa_packed_decode_with_lse_triton",
    "sparse_gqa_decode_splitk_triton",
    "qwen_sparse_fa3_page_table_triton",
    "sparse_gqa_paged_prefill_triton",
]
