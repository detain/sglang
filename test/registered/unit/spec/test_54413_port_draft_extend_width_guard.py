"""Ported ring accessory (b): the QSA draft-extend width guard (#54413).

WHAT: DraftBackendFactory.create_draft_extend_backend now refuses to create a
QSA draft-extend backend when the maximum draft-extend window (adaptive
capacity max_speculative_num_draft_tokens() plus the multi-layer boundary-KV
front rows) exceeds the draft pool's QSA compress ratio -- before capture and
before any state write. The refusal message carries the
SGLANG_ENABLE_MTP_BOUNDARY_KV_FIX=0 hint when front rows are the widening
cause.

PORT PROVENANCE: accessory (b) of /tmp/opencode/ring-audit-2026-12-03/
RING-DECISION.md section 3 item 2 -- squash-port of upstream ce7751b526
(guard + factory param + worker pass-through) unioned with the 40a8afeade
finalization (error-message front_hint; the test's rename to
test_qsa_draft_extend_width_guard). The width is verified ONLY against the
fork pool attribute qsa_compress_ratio, never a qsa_ring_size attribute --
that attribute is the double-sizing vector the audit rejects and it must not
enter this tree. The sizing commits (3b39db0bf7/5723dbac4f) and
012e853665 (#45865) are REJECTED per the same audit; entry-285/287 stay.

HOSTING NOTE (why this is a NEW file): upstream grew the case inside
test/registered/kernels/ops/attention/qsa/test_qsa.py, whose pins
(84P/140S EXACT, kernels/qsa dir 571 collects) must hold unchanged under
this wave; the case lives here self-contained instead. Upstream's
_compressed_config_namespace helper is copied locally rather than imported
across test modules.

BOOT SURFACE: the fork's prod NEXTN worker (EAGLEWorkerV2) constructs the
factory with no front tokens, so the guard evaluates to
max_draft_tokens(4) <= ratio(4) on the prod steps3/topk1/draft4 shape --
pass-through, behavior-neutral there. The raise path is reachable only on
multi-layer EAGLE configs (which carry the boundary-KV front), where it
fails loud before capture exactly as upstream intends.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.test.test_utils import published_topology

COMPRESS_RATIO = 4
TOKEN_TOPK = 2048


def _compressed_config_namespace(**overrides):
    fields = dict(
        model_type="qwen4_exp",
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=TOKEN_TOPK,
        indexer_compress_ratio=COMPRESS_RATIO,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def qsa_spec_config():
    # Fork adaptation: upstream's fixture only overrode server args; the
    # fork's QSA pool reads the published parallel bag
    # (qsa_cache_sharding_rank), so publish a WORLD-zero test topology --
    # the standard unit/spec idiom -- around every pool construction.
    with published_topology():
        yield get_spec()


@pytest.mark.parametrize(
    ("ratio", "active", "maximum", "front", "supported"),
    [
        (2, 4, 4, 0, False),
        (2, 2, 4, 0, False),
        (2, 2, 2, 1, False),
        (4, 4, 4, 0, True),
        (2, 2, 2, 0, True),
    ],
    ids=[
        "smaller-draft-ratio",
        "adaptive-maximum",
        "widened-front",
        "same-ratio",
        "safe-smaller-ratio",
    ],
)
def test_qsa_draft_extend_width_guard(
    ratio, active, maximum, front, supported, qsa_spec_config
):
    config = _compressed_config_namespace(
        indexer_compress_ratio=ratio, indexer_budget=ratio * 512
    )
    pool = QSATokenToKVPool(
        size=64,
        dtype=torch.bfloat16,
        page_size=4,
        head_num=1,
        head_dim=16,
        full_attention_layer_ids=[0],
        device="cpu",
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=16,
        qsa_compress_ratio=ratio,
        qsa_token_topk=ratio * 512,
        num_request_slots=3,
    )
    runner = SimpleNamespace(
        token_to_kv_pool=pool,
        model_config=SimpleNamespace(hf_config=config),
        draft_attention_backend=None,
        device="cpu",
    )
    factory = DraftBackendFactory(
        runner,
        topk=1,
        speculative_num_steps=active - 1,
        qsa_profile=parse_qsa_profile(config),
        draft_extend_num_front_tokens=front,
    )
    with qsa_spec_config.override(
        speculative_num_draft_tokens=active,
        max_speculative_num_draft_tokens=maximum,
    ):
        if supported:
            backend = factory.create_draft_extend_backend()
            assert backend.token_to_kv_pool is pool
        else:
            with pytest.raises(
                NotImplementedError, match="draft pool's compress ratio"
            ) as exc_info:
                factory.create_draft_extend_backend()
            if front:
                assert "SGLANG_ENABLE_MTP_BOUNDARY_KV_FIX=0" in str(exc_info.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
