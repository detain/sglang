from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang.srt.mem_cache.allocation_sizing as allocation_sizing
import sglang.srt.speculative.eagle_utils as eagle
from sglang.srt.managers.req import ReqKvInfo


# merge-#7 B2 re-seam: the fork-era get_alloc_reserve_per_decode() seam died with
# upstream's allocation-sizing split; decode_alloc_targets now takes its lookahead
# from allocation_sizing.get_decode_ahead, so that is the patch point. The
# penalty bookkeeping this entrypoint used to drive (cumulate_penalty_output_
# tokens, sampling_info) moved into the sampling pipeline and its pins went with
# it; the req_to_token capacity assert moved out of eagle_prepare_for_decode
# into alloc_for_spec_decode's front guard (allocation.py, "row width" raise).
@pytest.mark.parametrize("bs", [0, 1, 3, 128])
@pytest.mark.parametrize("needed", [False, True])
@pytest.mark.parametrize("page", [1, 64])
def test_skip_allocation(monkeypatch, bs, needed, page):
    reqs = []
    for i in range(bs):
        kv = ReqKvInfo()
        kv.kv_allocated_len = 128
        kv.kv_committed_len = 125 if needed and i == 0 else 112
        reqs.append(SimpleNamespace(kv=kv, decode_batch_idx=0))
    batch = SimpleNamespace(
        reqs=reqs,
        maybe_evict_swa=Mock(),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=page),
        device="cpu",
        tree_cache=object(),
        req_to_token_pool=object(),
        req_pool_indices=torch.arange(bs),
    )
    monkeypatch.setattr(allocation_sizing, "get_decode_ahead", lambda: 8)
    alloc = Mock()
    monkeypatch.setattr(eagle, "alloc_for_spec_decode", alloc)
    tensor = Mock(wraps=torch.tensor)
    monkeypatch.setattr(eagle.torch, "tensor", tensor)
    eagle.eagle_prepare_for_decode(batch)
    assert all(r.decode_batch_idx == 1 for r in reqs)
    batch.maybe_evict_swa.assert_called_once()
    if needed and bs:
        assert tensor.call_count == 2
        assert alloc.call_count == 1
        expected = ((133 + page - 1) // page) * page - 128
        assert alloc.call_args.kwargs["num_needed_tokens"] == expected
    else:
        assert tensor.call_count == 0
        alloc.assert_not_called()


def test_preserve_capacity_assertion(monkeypatch):
    kv = ReqKvInfo()
    kv.kv_allocated_len = 100
    kv.kv_committed_len = 100
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(kv=kv, decode_batch_idx=0)],
        maybe_evict_swa=Mock(),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=64),
        device="cpu",
        tree_cache=SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(page_size=64)
        ),
        req_to_token_pool=SimpleNamespace(
            row_width=64, req_to_token=torch.empty(1, 128), device="cpu"
        ),
        req_pool_indices=torch.arange(1),
    )
    monkeypatch.setattr(allocation_sizing, "get_decode_ahead", lambda: 8)
    # target = ceil64(100 + 8) = 128 > row_width 64: the guard in
    # alloc_for_spec_decode must refuse the write before touching the pool.
    with pytest.raises(RuntimeError, match="exceeds the req_to_token row width"):
        eagle.eagle_prepare_for_decode(batch)
