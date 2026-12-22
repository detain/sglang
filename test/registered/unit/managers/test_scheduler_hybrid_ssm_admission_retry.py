"""With a PrefillAdder stand-in that refuses every request with NO_TOKEN, the
waiting request is re-offered each round for every model shape (#46643 cleared
the batch_is_full latch unconditionally, superseding the entry-198 hybrid-SSM
gate). A retry whose prefix match finds no Mamba slot for the state copy is
refused and stays queued instead of raising, and is admitted once capacity
recovers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import empty_request_lists
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.base_prefix_cache import (
    IncLockRefResult,
    MambaCowAllocError,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _RefusingAdder:
    """PrefillAdder stand-in: every add_one_req is refused with NO_TOKEN."""

    calls = 0

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_mamba_slots = None
        self.rem_chunk_tokens = 4096
        self.page_size = 1
        # Merged admission loop reads: the chunk-wait latch, the counted-requests
        # ledger and the budget's state-awareness (these rounds are the classic
        # non-state pool).
        self.chunked_req_waits = False
        self.counted_reqs = []
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.running_batch = kwargs.get("running_batch") or (
            args[3] if len(args) > 3 else None
        )

    def budget_state(self):
        return AddReqResult.CONTINUE

    def chunk_budget_exhausted(self):
        return False

    def should_defer(self, req):
        # Upstream #46977-era admission seam: only the real budget defers.
        return False

    def batch_is_full_after_rejection(self, req):
        # Upstream #46977 helper the rejection path consults.
        return bool(self.can_run_list) or not self.running_batch.is_empty()

    def add_chunked_req(self, req):
        return req

    def preempt_to_schedule(self, req):
        return False

    def add_one_req(self, req, **kwargs):
        _RefusingAdder.calls += 1
        return AddReqResult.NO_TOKEN


class _Req(SimpleNamespace):
    # The scheduler keeps admitted requests in a set.
    __eq__ = object.__eq__
    __hash__ = object.__hash__
    # Merged ReqList bookkeeping: move()/the lists stamp the owning list.
    owner_list = None


def _req():
    return _Req(
        rid="r1",
        beam_group=None,
        session=None,
        lora_id=None,
        init_next_round_input=MagicMock(),
        kv=SimpleNamespace(
            holds_kv=False,
            holds_mamba=False,
            mamba_cow_src_index=None,
            mamba_needs_clear=False,
        ),
    )


def _scheduler(*, is_hybrid_ssm: bool) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    # Upstream (in-window) moved the scheduler's queues onto IndexedReqList;
    # the shared fixture builds the empty lists the properties need.
    empty_request_lists(s)
    s.grammar_manager = MagicMock()
    s.grammar_manager.has_waiting_grammars.return_value = False
    s.enable_lmcache = False
    s.enable_hierarchical_cache = False
    s.enable_hicache_storage = False
    s.enable_unified_cache_external_linker = False
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.is_hybrid_ssm = is_hybrid_ssm
    s.tree_cache = SimpleNamespace(
        supports_mamba=lambda: True,
        buffer_pipeline=None,
        req_to_token_pool=SimpleNamespace(),
    )
    move([_req()], s.waiting_queue)
    # Merged: chunked_req is a read-only view over the chunked_reqs list that
    # empty_request_lists already installed (empty => None).
    s.min_free_slots_delayer = None
    s.request_retirer = MagicMock()
    s.invariant_checker = MagicMock()
    s.get_num_allocatable_reqs = lambda *args, **kwargs: 1
    # Upstream #51667 moved the ranking seam from Scheduler.policy to
    # schedule_planner; plain queue scan, bounded LPM is not part of these
    # rounds.
    s.schedule_planner = MagicMock()
    s.schedule_planner.calc_priority.side_effect = lambda q, *a, **k: list(q)
    # Merged: the scheduler gates the bounded candidate generator on
    # planner.bounded_lpm_active; these rounds are a plain queue scan.
    s.schedule_planner.bounded_lpm_active = False
    s.schedule_planner._bounded_active = False
    # Merged admission surface: upstream moved the chunk resize to
    # planner.next_chunk_tokens; these rounds have none, keep it verbatim.
    s.schedule_planner.next_chunk_tokens.side_effect = (
        lambda req, waiting, chunk_tokens, page_size, **kwargs: chunk_tokens
    )
    s.truncation_align_size = None
    # Merged post-loop plan assembly admits the batch's sampling params.
    s.sampling_params_pool = MagicMock()
    s.chunked_prefill_size = 4096
    s.enable_dynamic_chunking = False
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
    )
    s.page_size = 1
    s.token_to_kv_pool_allocator = MagicMock()
    # Merged: the scheduler reads the state-slot seam; classic rounds have
    # no mamba allocator on the token pool.
    s.token_to_kv_pool_allocator.state_slots = None
    s.new_token_ratio_tracker = SimpleNamespace(current=1.0)
    s.max_prefill_tokens = 4096
    s.is_mixed_chunk = False
    s.processed_tokens_counter = 0
    s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = 1
    s.max_running_requests = 4
    s.dllm_config = None
    s.enable_lora = False
    s.lora_drainer = None
    s.req_to_token_pool = SimpleNamespace()
    s.hisparse_coordinator = None
    # Merged shape: disaggregation_mode is a read-only view of the published
    # PD config; the round drivers patch current_disaggregation_mode instead.
    s.truncation_align_size = None
    return s


class TestHybridSsmAdmissionRetry(CustomTestCase):
    def _rounds(self, s, n):
        running_batch = SimpleNamespace(
            batch_is_full=False, reqs=[], is_empty=lambda: False
        )
        _RefusingAdder.calls = 0
        with (
            patch("sglang.srt.managers.scheduler.PrefillAdder", _RefusingAdder),
            patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=SimpleNamespace(enable_flexkv=False),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(
                    prefill_max_requests=None,
                    max_running_requests_cap=None,
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler.current_disaggregation_mode",
                return_value=DisaggregationMode.NULL,
            ),
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_mis=False),
                ),
            ),
        ):
            for _ in range(n):
                ret, running_batch = Scheduler._get_new_batch_prefill_raw(
                    s, prefill_delayer_single_pass=None, running_batch=running_batch
                )
                self.assertIsNone(ret)
        return _RefusingAdder.calls, running_batch.batch_is_full

    def test_hybrid_ssm_retries_admission_every_round(self):
        calls, _ = self._rounds(_scheduler(is_hybrid_ssm=True), 3)
        self.assertEqual(calls, 3)

    def test_non_hybrid_model_retries_admission_every_round(self):
        calls, _ = self._rounds(_scheduler(is_hybrid_ssm=False), 3)
        self.assertEqual(calls, 3)


class _ScriptedAdder(_RefusingAdder):
    """PrefillAdder stand-in that returns scripted results, admitting the
    request on CONTINUE."""

    script = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.preempt_list = []

    def add_one_req(self, req, **kwargs):
        _ScriptedAdder.calls += 1
        res = _ScriptedAdder.script.pop(0)
        if res == AddReqResult.CONTINUE:
            self.can_run_list.append(req)
        return res


class TestMambaCowAllocRefusal(CustomTestCase):
    def test_cow_alloc_failure_raises_recoverable_error(self):
        # The matched node is locked during eviction and nothing else is
        # evictable, so the copy-on-write slot cannot be allocated.
        node = SimpleNamespace(id=3)
        locks = []
        # The component reads its slots through the cache's kv_storage seam
        # (#46970x layout, MERGE-5 B3-5; MERGE-#6 B3-era tree_sub_pool gained
        # the family kwarg); an empty pool takes every slot.
        storage = SimpleNamespace(
            tree_sub_pool=lambda ct, family=None: "mamba",
            take_state_slots=lambda sub_pool, n: None,
        )
        cache = SimpleNamespace(
            kv_storage=lambda: storage,
            req_to_token_pool=SimpleNamespace(
                mamba_allocator=SimpleNamespace(alloc=lambda n: None)
            ),
            inc_lock_ref=lambda n: locks.append(("inc", n)) or IncLockRefResult(),
            dec_lock_ref=lambda n, params: locks.append(("dec", n)),
            evict_for_alloc=lambda params: None,
        )
        component = object.__new__(MambaComponent)
        component.cache = cache
        component.tree_core = SimpleNamespace(
            get_component_device_value=lambda n, ct: torch.tensor([5])
        )
        component.component_type = ComponentType.MAMBA
        kv = SimpleNamespace(
            holds_mamba=False,
            mamba_pool_idx=None,
            mamba_cow_src_index=None,
            mamba_needs_clear=True,
        )
        params = MatchPrefixParams(key=None, cow_mamba=True, req=SimpleNamespace(kv=kv))
        with self.assertRaises(MambaCowAllocError):
            component.finalize_match_result_in_cache(
                params, SimpleNamespace(best_match_node=node)
            )
        self.assertEqual(locks, [("inc", node), ("dec", node)])
        self.assertIsNone(kv.mamba_pool_idx)
        self.assertIsNone(kv.mamba_cow_src_index)

    def test_request_stays_queued_until_mamba_capacity_recovers(self):
        s = _scheduler(is_hybrid_ssm=True)
        req = next(iter(s.waiting_queue))
        req.token_indices_to_pool = None
        # Round 1: the adder refuses. Round 2: the prefix match can no longer
        # allocate a Mamba slot for the state copy. Round 3: capacity is back.
        req.init_next_round_input.side_effect = [
            None,
            MambaCowAllocError("Can not alloc mamba cache"),
            None,
        ]
        _ScriptedAdder.script = [AddReqResult.NO_TOKEN, AddReqResult.CONTINUE]
        _ScriptedAdder.calls = 0
        s.tree_cache.storage_prefetch_retries = None
        s.enable_priority_scheduling = False
        s.load_inquirer = MagicMock()
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.tp_worker.model_runner.prefill_aware_swa = False
        running_batch = SimpleNamespace(
            batch_is_full=False, reqs=[], is_empty=lambda: False
        )
        results = []
        with (
            patch("sglang.srt.managers.scheduler.PrefillAdder", _ScriptedAdder),
            patch("sglang.srt.managers.scheduler.ScheduleBatch") as schedule_batch,
            patch("sglang.srt.managers.scheduler.PrefillStats"),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=SimpleNamespace(enable_flexkv=False),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(
                    prefill_max_requests=None,
                    max_running_requests_cap=None,
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler.current_disaggregation_mode",
                return_value=DisaggregationMode.NULL,
            ),
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_mis=False),
                ),
            ),
        ):
            for _ in range(3):
                ret, running_batch = Scheduler._get_new_batch_prefill_raw(
                    s, prefill_delayer_single_pass=None, running_batch=running_batch
                )
                results.append((ret, list(s.waiting_queue), _ScriptedAdder.calls))

        # The failed state copy is a refusal: no add_one_req, request queued.
        self.assertIsNone(results[1][0])
        self.assertEqual(results[1][1], [req])
        self.assertEqual(results[1][2], 1)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        # Recovered capacity admits the request.
        self.assertIs(results[2][0], schedule_batch.init_new.return_value)
        self.assertEqual(results[2][1], [])
        self.assertEqual(results[2][2], 2)
        self.assertEqual(schedule_batch.init_new.call_args.args[0], [req])


if __name__ == "__main__":
    unittest.main()
