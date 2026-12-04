"""The EXTEND autotune pass must size its dummy from the pool's live row surface.

Merge-#7 landed upstream #53249 ("Own the req_to_token row width on the pool as
``row_width``"): the stored ``max_context_len`` attribute left the pool classes
and the row width became the ``row_width`` property — exactly ``req_to_token``'s
column count. B4's re-plant of the entry-176/304 EXTEND pass re-planted the
consumer with the OLD attribute read, so both schedulers died at CUDA-graph
warmup::

    flashinfer_autotune.py:821 in maybe_flashinfer_autotune_extend
        max_tokens_per_req=mr.req_to_token_pool.max_context_len
    AttributeError: 'HybridReqToTokenPool' object has no attribute 'max_context_len'

This suite drives the pass CPU-side with the REAL pool classes it must serve —
no stub can lag the rename again, which is exactly how the merge's own S-EXT1
family stayed green through the crash: its SimpleNamespace stub still spelled
the dead attribute. The dummy shape itself is pinned to the numbers the
pre-merge tree produced for the same table (256 rows x 8192 columns), so the
fix is proven value-preserving, not merely attribute-silencing.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.test.test_utils import CustomTestCase

# Same boot shape family as test_flashinfer_autotune_sync.py: the prefill
# ceiling the scheduler carries and the request table that fronts it.
EXTEND_TOKENS = 16384
EXTEND_SEQS = 256
ROW_WIDTH = 8192
VOCAB = 163840


def _full_attn_pool():
    """The pool a non-hybrid target/draft worker reaches line 821 with."""
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    return ReqToTokenPool(
        size=EXTEND_SEQS,
        row_width=ROW_WIDTH,
        device="cpu",
        enable_memory_saver=False,
    )


def _hybrid_pool():
    """The pool the 2026-12-04 boot crashed on (Qwen3.8-Flash-Next shape)."""
    from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=8,
        n_groups=1,
        num_heads=2,
        head_dim=4,
        state_size=4,
        conv_kernel=4,
    )
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"):
        cache_params = Mamba2CacheParams(shape=shape, layers=[0])
    return HybridReqToTokenPool(
        size=EXTEND_SEQS,
        mamba_size=64,
        mamba_spec_state_size=EXTEND_SEQS,
        row_width=ROW_WIDTH,
        device="cpu",
        enable_memory_saver=False,
        cache_params=cache_params,
        mamba_layer_ids=[0],
        enable_mamba_extra_buffer=False,
        speculative_num_draft_tokens=3,
    )


def _run_extend_pass(pool, *, seqs_capped_by_req_pool: bool = True) -> dict:
    """Run the EXTEND pass on a fake runner over ``pool``; return the dummy run's shape."""
    seen = {}

    def _dummy_run(**kw):
        seen["batch_size"] = kw["batch_size"]
        seen["per_req"] = kw["extend_num_tokens_per_req"]
        # Clone NOW: the pass zeroes the buffer again after the forward.
        seen["ids"] = kw["buffers"].input_ids.clone()

    runner = SimpleNamespace(
        model_runner=SimpleNamespace(
            canary_manager=None,
            model=object(),
            model_config=SimpleNamespace(vocab_size=VOCAB),
            is_generation=True,
            is_draft_worker=False,
            req_to_token_pool=pool,
            attn_backend=SimpleNamespace(
                extend_dummy_seqs_capped_by_req_pool=seqs_capped_by_req_pool
            ),
        ),
        _alloc_dummy_decode_buffers=lambda max_bs, *, num_tokens_per_req, **kw: (
            SimpleNamespace(
                input_ids=torch.zeros(max_bs * num_tokens_per_req, dtype=torch.int64)
            )
        ),
        _dummy_run=_dummy_run,
    )
    with patch.multiple(
        autotune,
        run_flashinfer_autotune_forward=lambda mr, fn, **kw: fn(),
        max_prefill_buffer_tokens=lambda: EXTEND_TOKENS,
        get_schedule=lambda: SimpleNamespace(max_prefill_tokens=EXTEND_TOKENS),
        get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
        get_parallel=lambda: SimpleNamespace(
            attn_tp_size=1, tp_group=SimpleNamespace(world_size=1)
        ),
    ):
        autotune.maybe_flashinfer_autotune_extend(runner, decode_num_tokens=EXTEND_SEQS)
    return seen


class TestPoolRowSurface(CustomTestCase):
    """The merged pool classes carry the row width as row_width, nowhere else."""

    def test_pools_expose_row_width_only(self):
        for build in (_full_attn_pool, _hybrid_pool):
            with self.subTest(pool=build.__name__):
                pool = build()
                self.assertEqual(pool.row_width, ROW_WIDTH)
                self.assertEqual(pool.req_to_token.shape[1], pool.row_width)
                self.assertFalse(
                    hasattr(pool, "max_context_len"),
                    "a pool grew max_context_len back; the rename class this "
                    "suite pins needs re-judging before the drift tests retire",
                )

    def test_decode_flavored_pools_expose_row_width_too(self):
        # The PD-decode gate returns before line 821, but every pool shape
        # the function could ever meet must carry the same surface.
        from sglang.srt.disaggregation.decode import (
            DecodeReqToTokenPool,
            HybridMambaDecodeReqToTokenPool,
        )

        for pool_cls in (DecodeReqToTokenPool, HybridMambaDecodeReqToTokenPool):
            with self.subTest(pool=pool_cls.__name__):
                self.assertIsInstance(getattr(pool_cls, "row_width"), property)
                self.assertFalse(hasattr(pool_cls, "max_context_len"))


class TestExtendPassSizesFromRowWidth(CustomTestCase):
    """The crash site must reach the dummy forward over BOTH pool shapes."""

    def test_extend_pass_computes_dummy_shape_without_attribute_error(self):
        for build in (_full_attn_pool, _hybrid_pool):
            with self.subTest(pool=build.__name__):
                seen = _run_extend_pass(build())
                # Value semantics: the pre-merge tree read max_context_len=8192
                # here and the sync family pinned this exact dummy shape.
                self.assertEqual(seen["batch_size"], EXTEND_SEQS)
                self.assertEqual(seen["per_req"], EXTEND_TOKENS // EXTEND_SEQS)
                # The per-request window can never exceed a table row.
                self.assertLessEqual(seen["per_req"], build().row_width)
                # The pass ran to the tuned forward: the seeded ids are the
                # distinct S-EXT1 rows, not zeros.
                ids = seen["ids"]
                self.assertEqual(ids.numel(), EXTEND_TOKENS)
                self.assertEqual(ids.unique().numel(), EXTEND_TOKENS)

    def test_extend_pass_uncapped_seqs_arm_reaches_row_width_too(self):
        # max_seqs=None is the other arm of the same call expression; the
        # max_tokens_per_req argument is evaluated either way.
        for build in (_full_attn_pool, _hybrid_pool):
            with self.subTest(pool=build.__name__):
                seen = _run_extend_pass(build(), seqs_capped_by_req_pool=False)
                self.assertEqual(seen["batch_size"], EXTEND_TOKENS)
                self.assertEqual(seen["per_req"], 1)
                self.assertEqual(seen["ids"].numel(), EXTEND_TOKENS)


if __name__ == "__main__":
    unittest.main()
