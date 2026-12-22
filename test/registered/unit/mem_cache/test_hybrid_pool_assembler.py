"""Unit tests for hybrid HiCache pool assembly."""

import math
import threading
import unittest
from functools import partial
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.srt.configs.inkling import (
    InklingConvCacheParams,
    InklingConvStateShape,
    InklingStateDType,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    StackBuildResult,
    _check_device_pools_present,
    _KvStrategy,
    _log_mamba_host_coverage,
    _mamba_host_bytes_per_slot,
    _require_single_row_dsv4_swa_pages,
    _resolve_hicache_mamba_split,
    build_host_pool_group,
    build_hybrid_swa_group,
    build_pool_entry,
    build_unified_host_stack,
    validate_fused_hicache_draft,
)
from sglang.srt.mem_cache.kv.decl import MHAGeometry, WindowLifetime
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView, MHAHostLayout
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MambaPool,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host import dsa as pool_host_dsa
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBlockGroupPrefetch(CustomTestCase):
    def setUp(self):
        self.pool = PoolName.DEEPSEEK_V4_C128
        self.controller = SimpleNamespace(
            page_size=128,
            mem_pool_host=SimpleNamespace(
                anchor_entry=SimpleNamespace(name=PoolName.KV),
                entry_map={
                    self.pool: SimpleNamespace(host_pool=SimpleNamespace(page_size=16))
                },
            ),
            append_host_mem_release=MagicMock(),
        )

    def _transfer(self, **kwargs):
        return PoolTransfer(
            name=self.pool,
            keys=["__placeholder__"] * 4,
            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
            block_pages=16,
            group_pages=1,
            **kwargs,
        )

    def test_shared_allocation_counts_complete_blocks(self):
        for hit_pages, slots in (
            (0, 0),
            (15, 0),
            (16, 16),
            (31, 16),
            (32, 32),
            (80, 64),
        ):
            for trimmed in (False, True):
                with self.subTest(hit_pages=hit_pages, trimmed=trimmed):
                    transfer = self._transfer()
                    operation = SimpleNamespace(
                        pool_transfers=[transfer],
                        sidecar_hash_values=["original"] if trimmed else None,
                        sidecar_hit_pages=hit_pages,
                    )
                    need_size = 0 if trimmed else hit_pages * 128
                    requests, transfers = (
                        HybridCacheController._shared_prefetch_requests(
                            self.controller, operation, need_size
                        )
                    )
                    self.assertEqual(
                        requests, [(PoolName.KV, need_size), (self.pool, slots)]
                    )
                    self.assertIs(transfers[0], transfer)

    def test_empty_block_plan_does_not_allocate_a_page(self):
        transfer = self._transfer()
        for keys in (None, []):
            with self.subTest(keys=keys):
                transfer.keys = keys
                operation = SimpleNamespace(
                    pool_transfers=[transfer], sidecar_hash_values=None
                )
                requests, _ = HybridCacheController._shared_prefetch_requests(
                    self.controller, operation, 4096
                )
                self.assertEqual(requests[-1], (self.pool, 0))

    def test_sync_rewrites_endpoints_and_releases_only_excess_slots(self):
        hashes = [f"H{i}" for i in range(1, 65)]
        for hit_pages, blocks in ((0, 0), (15, 0), (16, 1), (31, 1), (32, 2), (64, 4)):
            with self.subTest(hit_pages=hit_pages):
                release = self.controller.append_host_mem_release
                release.reset_mock()
                transfer = self._transfer(host_indices=torch.arange(64))
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], hashes, hit_pages
                )
                self.assertEqual(
                    transfer.keys, [f"H{16 * i}" for i in range(1, blocks + 1)]
                )
                self.assertEqual(
                    transfer.host_indices.tolist(), list(range(blocks * 16))
                )
                if blocks < 4:
                    release.assert_called_once()
                    freed = release.call_args.kwargs["extra_pools"]
                    self.assertEqual(len(freed), 1)
                    self.assertEqual(freed[0].name, self.pool)
                    self.assertEqual(
                        freed[0].host_indices.tolist(), list(range(blocks * 16, 64))
                    )
                else:
                    release.assert_not_called()
                release.reset_mock()
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], hashes, hit_pages
                )
                release.assert_not_called()

    def test_sync_does_not_free_unallocated_or_derived_slots(self):
        for derived in (False, True):
            with self.subTest(derived=derived):
                indices = torch.arange(64) if derived else None
                transfer = self._transfer(
                    host_indices=indices,
                    indices_from_pool=PoolName.KV if derived else None,
                )
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], [f"H{i}" for i in range(1, 33)], 32
                )
                self.assertEqual(transfer.keys, ["H16", "H32"])
                self.assertIs(transfer.host_indices, indices)
        self.controller.append_host_mem_release.assert_not_called()

    def test_trailing_window_still_uses_last_hit_hashes(self):
        transfer = PoolTransfer(
            name=self.pool,
            keys=["planned"] * 4,
            host_indices=torch.arange(64),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        HybridCacheController._sync_trailing_keys(
            self.controller, [transfer], ["H1", "H2", "H3", "H4"], 2
        )
        self.assertEqual(transfer.keys, ["H1", "H2"])
        self.assertEqual(transfer.host_indices.tolist(), list(range(32)))
        freed = self.controller.append_host_mem_release.call_args.kwargs["extra_pools"][
            0
        ]
        self.assertEqual(freed.host_indices.tolist(), list(range(32, 64)))


class TestDeepSeekV4SWAPageLayout(CustomTestCase):
    def test_split_physical_rows_are_rejected_for_hicache_consumers(self):
        with self.assertRaisesRegex(ValueError, "direct SWA KV layout"):
            _require_single_row_dsv4_swa_pages(
                logical_page_size=256,
                physical_page_size=64,
                consumer="test consumer",
            )

    def test_matching_page_geometry_is_supported(self):
        _require_single_row_dsv4_swa_pages(
            logical_page_size=256,
            physical_page_size=256,
            consumer="test consumer",
        )


class TestHybridStageLayerMappings(CustomTestCase):
    def test_minimax_rejects_unrestorable_modes_before_host_allocation(self):
        for pp_size, index_kv_pool, error, message in (
            (2, None, NotImplementedError, "pipeline parallelism"),
            (1, object(), ValueError, "value-bearing"),
        ):
            with (
                self.subTest(pp_size=pp_size),
                patch.object(hybrid_pool_assembler, "build_kv_host_pool") as allocate,
                self.assertRaisesRegex(error, message),
            ):
                try:
                    hybrid_pool_assembler.build_minimax_sparse_hicache_stack(
                        params=SimpleNamespace(pp_size=pp_size),
                        sparse_pool=SimpleNamespace(index_kv_pool=index_kv_pool),
                        load_cache_event=None,
                        storage_backend=None,
                    )
                finally:
                    allocate.assert_not_called()


def _dsa_pool_stub(*, layer_num: int, size: int = 4096, shard: tuple | None = None):
    """DSATokenToKVPool shape without CUDA. ``shard=(rank, size)`` marks the pool
    layer-sharded with rank owning a contiguous local layer range."""
    pool = object.__new__(DSATokenToKVPool)
    pool.layer_num = layer_num
    pool.size = size
    pool.start_layer = 0
    pool.end_layer = layer_num - 1
    pool.store_dtype = torch.bfloat16
    pool.kv_lora_rank = 512
    pool.qk_rope_head_dim = 64
    pool.kv_cache_dim = 576
    pool.index_head_dim = 128
    pool.quant_block_size = 128
    pool.device = "cpu"
    pool.page_size = 64
    pool.index_page_size = 64
    pool.index_kpool = 1
    pool.model_layer_ids = tuple(range(layer_num))
    pool.kv_buffer = [
        torch.empty((128, 1, 576), dtype=pool.store_dtype) for _ in range(layer_num)
    ]
    pool.data_ptrs = torch.tensor(
        [b.data_ptr() for b in pool.kv_buffer], dtype=torch.uint64
    )
    pool.kv_scale_buffer = None
    pool.dsa_kv_cache_store_fp8 = False
    pool.host_capacity_tokens = None
    pool.skip_topk_layers = [False] * layer_num
    pool.skip_kv_layers = [False] * layer_num
    pool.index_key_cache = SimpleNamespace(
        buffer=[torch.empty((2, 64 * 132), dtype=torch.uint8) for _ in range(layer_num)]
    )
    pool.layer_shard_enabled = shard is not None
    if shard is not None:
        from sglang.srt.layers.cp.utils import get_layer_shard_range

        rank, shard_size = shard
        pool.layer_shard_size = shard_size
        pool._owned_local_layer_range = lambda: get_layer_shard_range(
            rank, shard_size, layer_num
        )
    return pool


def _target_params(drafts=(), page_size=64):
    return SimpleNamespace(
        page_size=page_size,
        mtp_draft_device_pools=tuple(drafts),
        token_to_kv_pool_allocator=None,
        tp_cache_group=None,
        attn_cp_cache_group=None,
        attn_tp_cache_group=None,
        pp_cache_group=None,
    )


# Mirror geometry for the 4096-token stubs at page 64 and host ratio 2:
# 8256 host tokens (2 x 4096 plus one reserve page) = 129 pages. The MLA row is
# kv_cache_dim 576 x bf16 = 1152 B per layer. The DSA index row is 132 B per
# token, 8448 B per page, per layer.
_HOST_SIZE, _HOST_PAGES, _KV_ROW, _INDEX_ROW, _INDEX_PAGE = 8256, 129, 1152, 132, 8448


class TestDeclaredStackStructure(CustomTestCase):
    """Everything the controller reads from a declared target stack, pinned
    against the pre-declaration DSA and plain-KV assembly it replaced: entry
    order, anchor, device owners, layer mapper over every transfer layer,
    packed drafts, mirror geometry, controller arguments, sidecars."""

    def setUp(self):
        # Structural CPU tests allocate pageable memory, without CUDA registration.
        self.enterContext(
            patch.object(
                hybrid_pool_assembler,
                "DSAIndexerPoolHost",
                partial(pool_host_dsa.DSAIndexerPoolHost, pin_memory=False),
            )
        )

    def _run(self, *, pool, drafts, full_layer_mapping, page_size=64):
        from sglang.srt.mem_cache.pool_host.mla import (
            MLAHostAllocation,
            MLATokenToKVPoolHost,
        )

        def dummy_kv_host(**kwargs):
            pool = kwargs["kv_pool"]
            drafts = kwargs["mtp_draft_device_pools"]
            width = kwargs["kv_pool"].kv_cache_dim or (
                pool.kv_lora_rank + pool.qk_rope_head_dim
            )
            target_layer_num = (
                (pool.layer_num + pool.layer_shard_size - 1) // pool.layer_shard_size
                if pool.layer_shard_enabled
                else pool.layer_num
            )
            return MLATokenToKVPoolHost(
                MLAHostAllocation(
                    dtype=pool.store_dtype,
                    kv_lora_rank=pool.kv_lora_rank,
                    qk_rope_head_dim=pool.qk_rope_head_dim,
                    kv_cache_dim=width,
                    size_per_token=width
                    * pool.store_dtype.itemsize
                    * (target_layer_num + len(drafts)),
                    draft_layer_num=len(drafts),
                ),
                device_capacity_tokens=pool.size,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
                target_layer_num=target_layer_num,
                host_to_device_ratio=2,
                host_size=0,
                page_size=kwargs["page_size"],
                layout="page_first",
                pin_memory=False,
            )

        with (
            patch.object(hybrid_pool_assembler, "build_kv_host_pool", dummy_kv_host),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
        ):
            config = prepare_host_pool_config(
                root=pool,
                full_layer_mapping=dict(full_layer_mapping),
                transfer_layer_id_max=max(full_layer_mapping) + 1,
                transfer_page_size=page_size,
                packed_draft_device_pools=drafts,
            )
            group = build_host_pool_group(config=config)
            self.addCleanup(group.destroy)
        return SimpleNamespace(
            host_pool_group=group,
            sidecars=[c.sidecar_spec() for c in config.sidecars],
        )

    def test_dummy_kv_does_not_disable_indexer_allocation(self):
        pool = _dsa_pool_stub(layer_num=1)
        stack = self._run(pool=pool, drafts=(), full_layer_mapping={0: 0})
        indexer = stack.host_pool_group.get_pool(PoolName.INDEXER)
        self.assertFalse(indexer._is_dummy)
        self.assertIsNotNone(indexer.index_k_with_scale_buffer)


class TestPackedDraftPairing(CustomTestCase):
    """Packing appends draft layers to the target host_pools, so a draft must
    declare every target pool with an identical per-layer layout."""

    def test_draft_without_indexer_is_rejected(self):
        # The pre-declaration filter on ``index_k_with_scale_buffer`` dropped
        # such a draft silently, leaving its state without any host mirror.
        target = _dsa_pool_stub(layer_num=2)
        no_index = _dsa_pool_stub(layer_num=1)
        no_index.index_key_cache = SimpleNamespace(buffer=[])
        with self.assertRaisesRegex(ValueError, "differ from target"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(no_index,),
            )

    def test_draft_with_empty_index_layers_is_rejected(self):
        # A 0-row placeholder layer would be packed as a null device pointer.
        target = _dsa_pool_stub(layer_num=2)
        shared = _dsa_pool_stub(layer_num=1)
        shared.skip_topk_layers = [True]
        shared.index_key_cache = SimpleNamespace(buffer=[object()])
        with self.assertRaisesRegex(ValueError, "differ from target"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(shared,),
            )
        partial = _dsa_pool_stub(layer_num=2)
        partial.skip_topk_layers = [False, True]
        with self.assertRaisesRegex(ValueError, "exactly one KV layer"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(partial,),
            )

    def test_index_key_layout_mismatch_is_rejected(self):
        target = _dsa_pool_stub(layer_num=2)
        wide = _dsa_pool_stub(layer_num=1)
        wide.index_head_dim = 256
        with self.assertRaisesRegex(ValueError, "layout"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(wide,),
            )

    def test_pool_with_only_shared_topk_layers_declares_kv_only(self):
        pool = _dsa_pool_stub(layer_num=2)
        pool.skip_topk_layers = [True, True]
        self.assertEqual(
            [d.pool_name for d in pool.get_device_pool_infos()], [PoolName.KV]
        )


class TestKvHostPoolRow(CustomTestCase):
    """The legacy KV constructor takes its row width from the MLA pool (an fp8 DSA
    store is wider than kv_lora_rank + qk_rope_head_dim) and refuses packed
    drafts whose KV rows differ from the target's."""

    def _build(self, pool, drafts=(), host_cls=None):
        seen = {}
        for device_pool in (pool, *drafts):
            device_pool.model_layer_ids = tuple(range(device_pool.layer_num))
            device_pool.kv_buffer = [
                torch.empty(
                    (
                        device_pool.size + device_pool.page_size,
                        1,
                        device_pool.kv_cache_dim,
                    ),
                    dtype=device_pool.store_dtype,
                )
                for _ in range(device_pool.layer_num)
            ]
            device_pool.data_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in device_pool.kv_buffer],
                dtype=torch.uint64,
            )
            device_pool.kv_scale_buffer = None
            device_pool.dsa_kv_cache_store_fp8 = False
            device_pool.host_capacity_tokens = None

        def fake_host(buffer_info, ratio, size, page_size, layout, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(layer_num=kwargs["target_layer_num"])

        with (
            patch.object(
                hybrid_pool_assembler, "MLATokenToKVPoolHost", host_cls or fake_host
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_parallel",
                return_value=SimpleNamespace(dcp_enabled=False),
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_ratio=2,
                    hicache_size=0,
                    hicache_io_backend="kernel",
                    hicache_mem_layout="page_first",
                ),
            ),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
        ):
            hybrid_pool_assembler.build_kv_host_pool(
                kv_pool=pool,
                page_size=64,
                mtp_draft_device_pools=drafts,
            )
        return seen

    def test_packed_draft_with_a_different_kv_row_is_rejected(self):
        pool = _dsa_pool_stub(layer_num=2)
        draft = _dsa_pool_stub(layer_num=1)
        draft.store_dtype = torch.float8_e4m3fn
        # The host rejects the draft before it allocates anything.
        with self.assertRaisesRegex(ValueError, "KV row"):
            self._build(
                pool, (draft,), host_cls=hybrid_pool_assembler.MLATokenToKVPoolHost
            )
        self._build(pool, (_dsa_pool_stub(layer_num=1),))


class TestDevicePoolPlanning(CustomTestCase):
    def test_rejects_invalid_sources_and_duplicate_names_before_allocation(self):
        pool = _dsa_pool_stub(layer_num=2)
        kv, indexer = pool.get_device_pool_infos()
        cases = (
            (
                (
                    kv,
                    msgspec.structs.replace(
                        indexer, indices_from_pool=PoolName.INDEXER
                    ),
                ),
                "indices_from_pool",
            ),
            ((indexer,), "primary KV"),
            ((kv, indexer, indexer), "duplicate"),
        )
        for infos, error in cases:
            with self.subTest(error=error):
                pool.get_device_pool_infos = lambda: infos
                with self.assertRaisesRegex(ValueError, error):
                    prepare_host_pool_config(
                        root=pool,
                        full_layer_mapping={0: 0, 1: 1},
                        transfer_layer_id_max=2,
                        transfer_page_size=64,
                    )


class TestHostPoolPreflight(CustomTestCase):
    """Malformed device inputs must fail before reserving host memory."""

    def test_incompatible_packed_index_fails_before_allocation(self):
        target = _dsa_pool_stub(layer_num=2)
        bad_index = _dsa_pool_stub(layer_num=1)
        # Same 132 bytes per row, different key/scale format.
        bad_index.index_head_dim = 132
        bad_index.quant_block_size = 256
        for draft, error in ((bad_index, "index key layout"),):
            with (
                self.subTest(error=error),
                patch.object(hybrid_pool_assembler, "build_kv_host_pool") as allocate,
            ):
                with self.assertRaisesRegex(ValueError, error):
                    _KvStrategy().build(
                        cache=None,
                        kvcache=target,
                        params=_target_params((draft,)),
                        server_args=None,
                        load_cache_event=None,
                    )
                allocate.assert_not_called()

    def test_packed_draft_rejects_duplicate_pool_names(self):
        target = _dsa_pool_stub(layer_num=2)
        draft = _dsa_pool_stub(layer_num=1)
        declarations = draft.get_device_pool_infos()
        draft.get_device_pool_infos = lambda: (*declarations, declarations[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(draft,),
            )

    def test_transfer_range_is_not_the_number_of_entries(self):
        target = _dsa_pool_stub(layer_num=2)
        with self.assertRaisesRegex(ValueError, "transfer layer 4"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={0: 0, 4: 1},
                transfer_layer_id_max=2,
                transfer_page_size=64,
            )


class TestDeclaredPoolVerification(CustomTestCase):
    def _result_with(self, *names):
        group = SimpleNamespace(entry_map={n: object() for n in names})
        return StackBuildResult(
            host_pool_group=group,
            cache_controller=None,
            component_host_pools={},
            device_pool_names=(PoolName.KV, PoolName.INDEXER),
        )

    def test_missing_declared_indexer_raises(self):
        pool = _dsa_pool_stub(layer_num=2)
        with self.assertRaisesRegex(ValueError, "indexer"):
            _check_device_pools_present(
                kvcache=pool,
                result=self._result_with(PoolName.KV),
                strategy=_KvStrategy(),
            )


_ASSEMBLER = "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."


def _build_unified_swa_pool(page_size: int = 4, *, fused_draft=None):
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    return build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=2,
        head_dim=4,
        v_head_dim=4,
        swa_head_num=2,
        swa_head_dim=4,
        swa_v_head_dim=4,
        page_size=page_size,
        start_layer=0,
        end_layer=4,
        swa_attention_layer_ids=[3],
        full_attention_layer_ids=[0, 1, 2],
        total_bytes=4096,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
        fused_draft=fused_draft,
    )


def _build_unified_host_pair(bundle):
    pool = bundle.token_to_kv_pool
    return UnifiedPageEnvelopeHostPool.build_hybrid_swa_pool_pair(
        device_pools=tuple(map(pool.layer_router.view, ("full", "swa"))),
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=pool.page_size,
        layout="layer_first",
        pin_memory=False,
        allocator_type="default",
    )


class TestFusedDraftHiCacheValidation(CustomTestCase):
    def test_fused_draft_binding_uses_its_host_sub_pool(self):
        """Every fused band backs up its complete host entry."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        # The pool's window states no length: its sub-pool is "window", which
        # hosts as a window.
        for host in ("full", "window"):
            with self.subTest(host=host):
                placement = FusedDraftPlacement.from_counts(
                    counts={host: [1]},
                    geometries={host: geometry},
                )
                bundle = _build_unified_swa_pool(fused_draft=placement)
                draft = DraftMHAView(
                    arena=bundle.arena,
                    host_spec=bundle.storage.plan.sub_pool(host).spec,
                    layer_lanes={0: 0},
                    page_size=bundle.token_to_kv_pool.page_size,
                )
                validate_fused_hicache_draft(draft_device_pools=(draft,))
                layout = bundle.storage.host_layout(host)
                self.assertEqual(
                    layout.get_page_envelope_buffer().shape[1],
                    bundle.storage.plan.sub_pool(host).spec.entry_bytes()
                    * bundle.token_to_kv_pool.page_size,
                )

    def test_registration_checks_every_sub_pool_holding_draft_parts(self):
        """Each sub-pool holding draft parts, a draft-only band included, must
        back up to a host pool that keeps its complete entry; a target sub-pool
        holding no part is not checked."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1], "window_64": [1]},
            geometries={"full": geometry, "window_64": geometry},
            lifetimes={"window_64": WindowLifetime(window=64)},
        )
        storage = _build_unified_swa_pool(fused_draft=placement).storage
        hosting = storage.draft_hosting_sub_pools()
        self.assertEqual(set(hosting), {"full", "window_64"})
        envelope = object.__new__(UnifiedPageEnvelopeHostPool)

        def tree_cache(host_pool_of):
            entries = {
                storage.host_pool_name(name): SimpleNamespace(
                    host_pool=host_pool_of(name)
                )
                for name in hosting
            }
            return SimpleNamespace(
                kv_storage=lambda: storage,
                cache_controller=SimpleNamespace(
                    mem_pool_host=SimpleNamespace(entry_map=entries)
                ),
            )

        validate_fused_hicache_draft(tree_cache=tree_cache(lambda name: envelope))
        with self.assertRaisesRegex(
            ValueError, "'window_64' must preserve the complete declared entry"
        ):
            validate_fused_hicache_draft(
                tree_cache=tree_cache(
                    lambda name: envelope if name == "full" else object()
                )
            )


class TestUnifiedPageEnvelopeHostPool(CustomTestCase):
    def test_shared_hosts_use_one_captured_description_per_device_pool(self):
        """Shared backing and both hosts must consume the same captured views."""
        bundle = _build_unified_swa_pool()
        pool = bundle.token_to_kv_pool
        full, swa = map(pool.layer_router.view, ("full", "swa"))
        full_info = full.get_device_pool_infos()
        swa_info = swa.get_device_pool_infos()
        with (
            patch.object(full, "get_device_pool_infos", side_effect=[full_info]),
            patch.object(swa, "get_device_pool_infos", side_effect=[swa_info]),
            patch.object(
                full,
                "get_page_envelope_buffer",
                side_effect=AssertionError("recapture"),
            ),
            patch.object(
                swa, "get_page_envelope_buffer", side_effect=AssertionError("recapture")
            ),
            patch.object(
                full,
                "get_contiguous_buf_infos",
                side_effect=AssertionError("legacy read"),
            ),
            patch.object(
                swa,
                "get_contiguous_buf_infos",
                side_effect=AssertionError("legacy read"),
            ),
        ):
            full_host, swa_host = _build_unified_host_pair(bundle)
        self.addCleanup(full_host.destroy)
        self.addCleanup(swa_host.destroy)
        self.assertIs(
            full_host._device_page_buffer,
            full_info[0].buffer_info.page_envelope.pages,
        )
        self.assertIs(
            swa_host._device_page_buffer,
            swa_info[0].buffer_info.page_envelope.pages,
        )
        self.assertIs(
            full_host.shared_allocation_domain, swa_host.shared_allocation_domain
        )
        indices = full_host.alloc(full_host.available_size())
        self.assertIsNotNone(indices)
        self.assertIsNone(
            swa_host.alloc(swa_host.available_size() + swa_host.page_size)
        )
        full_host.free(indices)
        self.assertIsNotNone(swa_host.alloc(swa_host.page_size))

    def test_unbacked_page_view_is_rejected_before_host_allocation(self):
        """A reserved tensor view cannot authorize transfer beyond backed bytes."""
        bundle = _build_unified_swa_pool()
        full = bundle.token_to_kv_pool.layer_router.view("full")
        pages = full.get_page_envelope_buffer()
        accessible_bytes = pages.nbytes - pages.shape[1]
        with (
            patch.object(full._arena, "accessible_bytes", accessible_bytes),
            patch(
                "sglang.srt.mem_cache.pool_host.unified._SharedPageEnvelopeHostBacking"
            ) as backing,
        ):
            with self.assertRaisesRegex(ValueError, "page-envelope"):
                _build_unified_host_pair(bundle)
            backing.assert_not_called()

    def test_fused_draft_description_has_no_page_envelope(self):
        """Fused draft K/V rides in its host's envelopes, so describing it must not
        request an envelope of its own."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]}, geometries={"full": geometry}
        )
        bundle = _build_unified_swa_pool(fused_draft=placement)
        draft = DraftMHAView(
            arena=bundle.arena,
            host_spec=bundle.storage.plan.sub_pool("full").spec,
            layer_lanes={0: 0},
            page_size=bundle.token_to_kv_pool.page_size,
        )
        (info,) = draft.get_device_pool_infos()
        self.assertIsNone(info.buffer_info.page_envelope)
        for described, actual in zip(
            info.buffer_info.buffers.k, draft.k_buffer, strict=True
        ):
            self.assertIs(described, actual)

    def test_packed_drafts_are_not_silently_dropped_by_shared_arena(self):
        storage = _build_unified_swa_pool().token_to_kv_pool_allocator.storage
        draft = _build_unified_swa_pool().token_to_kv_pool
        for full_indices in (False, True):
            draft.swa_uses_full_indices = full_indices
            with (
                self.subTest(full_indices=full_indices),
                patch(_ASSEMBLER + "get_memory", return_value=_unified_memory(None)),
                patch(
                    _ASSEMBLER + "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch(_ASSEMBLER + "_get_allocator_type", return_value="default"),
                patch.object(
                    MHAHostLayout,
                    "build",
                    side_effect=NotImplementedError("packed pool reached host factory"),
                ),
                patch.object(
                    UnifiedPageEnvelopeHostPool, "build_hybrid_swa_pool_pair"
                ) as build_pair,
            ):
                with self.assertRaises(Exception):
                    build_unified_host_stack(
                        storage=storage,
                        params=_unified_params(storage, drafts=(draft,)),
                        cache=None,
                        load_cache_event=None,
                        storage_backend=None,
                    )
                build_pair.assert_not_called()

    def test_sidecar_read_error_is_a_cache_miss_with_unified_memory(self):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        seen_prefixes = []

        class FailingStorage:
            def batch_get_v2(self, transfers, *, extra_info=None):
                seen_prefixes.append(extra_info.prefix_keys)
                raise ValueError("sidecar read failed")

        self.addCleanup(reset_context)
        reset_context()
        publish(
            ServerArgs(model_path="dummy", enable_unified_memory=True),
            role="tokenizer",
        )
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.storage_backend = FailingStorage()
        cc.prefetch_sync_queue = Queue()
        cc.storage_stop_event = threading.Event()
        operation = PrefetchOperation(
            CacheRequestHandle("r", 0),
            [1],
            pool_transfers=[PoolTransfer(name=PoolName.SWA)],
        )
        operation.hash_value = ["h0"]
        operation.prefix_keys = ["prefix"]
        with self.assertLogs(level="ERROR"):
            cc._page_transfer_sidecar(operation, kv_completed_pages=1)
        ack = cc.prefetch_sync_queue.get_nowait()
        self.assertIs(ack.operation, operation)
        self.assertEqual(ack.pool_hits, {})
        self.assertTrue(cc.prefetch_sync_queue.empty())
        self.assertEqual(seen_prefixes, [["prefix", "h0"]])

    def test_shorter_prefetch_reserves_full_and_swa_without_mutating_probe_keys(self):
        page_size = 4
        full_pool, swa_pool = _build_unified_host_pair(
            _build_unified_swa_pool(page_size)
        )
        self.addCleanup(full_pool.destroy)
        self.addCleanup(swa_pool.destroy)
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = page_size
        cc.host_memory_mode = "cache"
        cc.attn_cp_group = cc.attn_tp_group = cc.tp_group = None
        cc.mem_pool_host = HostPoolGroup(
            [
                PoolEntry(PoolName.KV, full_pool, None, None),
                PoolEntry(PoolName.SWA, swa_pool, None, None),
            ]
        )
        hit_tokens = full_pool.available_size()
        hashes = [str(i) for i in range(hit_tokens // page_size)]
        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=hashes[-2:],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        operation = PrefetchOperation(
            CacheRequestHandle("r", 0),
            list(range(hit_tokens)),
            pool_transfers=[transfer],
        )
        operation.hash_value = hashes
        self.assertIsNone(cc.alloc_prefetch_host_buffers(operation, hit_tokens))
        fitting = [
            n
            for n in range(page_size, hit_tokens + 1, page_size)
            if cc.can_fit_prefetch_host_buffers(operation, n, empty=False)
        ]
        self.assertTrue(fitting)
        self.assertEqual(transfer.keys, hashes[-2:])
        length = max(fitting)
        self.assertLess(length, hit_tokens)
        host_indices = cc.alloc_prefetch_host_buffers(operation, length)
        self.assertEqual(host_indices.numel(), length)
        self.assertEqual(transfer.host_indices.numel(), 2 * page_size)
        self.assertEqual(
            transfer.keys, hashes[length // page_size - 2 : length // page_size]
        )
        cc.free_prefetch_host_buffers(operation, host_indices)

        # A hit-time rematch can trim some or all FULL pages while the entire
        # trailing SWA window still needs staging from the same shared arena.
        for full_tokens in (page_size, 0):
            with self.subTest(full_tokens=full_tokens):
                transfer.keys = hashes[-2:]
                operation.hash_value = list(hashes)
                operation.storage_hit_count = hit_tokens
                operation.sidecar_hash_values = None
                operation.prefetch_kv_page_offset = 0
                cc.trim_prefetch_full_head(operation, hit_tokens - full_tokens)
                self.assertEqual(
                    operation.prefetch_kv_page_offset,
                    (hit_tokens - full_tokens) // page_size,
                )
                self.assertTrue(
                    cc.can_fit_prefetch_host_buffers(operation, full_tokens)
                )
                host_indices = cc.alloc_prefetch_host_buffers(operation, full_tokens)
                self.assertEqual(host_indices.numel(), full_tokens)
                self.assertEqual(transfer.host_indices.numel(), 2 * page_size)
                self.assertEqual(transfer.keys, hashes[-2:])
                cc.free_prefetch_host_buffers(operation, host_indices)

    def test_shared_arena_can_reuse_bytes_across_sides(self):
        page_size = 4
        full_pool, swa_pool = _build_unified_host_pair(
            _build_unified_swa_pool(page_size)
        )
        self.addCleanup(full_pool.destroy)
        self.addCleanup(swa_pool.destroy)

        full_indices = full_pool.alloc(full_pool.available_size())
        self.assertIsNotNone(full_indices)
        self.assertIsNotNone(swa_pool.alloc(swa_pool.available_size()))
        self.assertIsNone(swa_pool.alloc(page_size))

        full_pool.free(full_indices[page_size:])
        self.assertIsNotNone(swa_pool.alloc(page_size))


class TestUnifiedPageEnvelopeSelection(CustomTestCase):
    """Raw-page backends retain the complete page-envelope host arena."""

    def test_raw_page_backends_select_the_envelope(self):
        storage = _build_unified_swa_pool().token_to_kv_pool_allocator.storage
        for backend, expected in (
            (None, "pair"),
            ("mori", "pair"),
            ("file", "pair"),
            ("mooncake", "kv host"),
            ("dynamic", "kv host"),
        ):
            with (
                self.subTest(backend=backend),
                patch(_ASSEMBLER + "get_memory", return_value=_unified_memory(backend)),
                patch(
                    _ASSEMBLER + "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch(_ASSEMBLER + "_get_allocator_type", return_value="default"),
                patch.object(
                    MHAHostLayout,
                    "build",
                    side_effect=NotImplementedError("kv host"),
                ),
                patch.object(
                    UnifiedPageEnvelopeHostPool,
                    "build_hybrid_swa_pool_pair",
                    side_effect=NotImplementedError("pair"),
                ),
            ):
                with self.assertRaises(NotImplementedError) as raised:
                    build_unified_host_stack(
                        storage=storage,
                        params=_unified_params(storage),
                        cache=None,
                        load_cache_event=None,
                        storage_backend=backend,
                    )
                self.assertEqual(str(raised.exception), expected)


def _unified_memory(backend):
    return SimpleNamespace(
        hicache_storage_backend=backend,
        hicache_size=0,
        hicache_ratio=1.0,
        hicache_io_backend="kernel",
        hicache_mem_layout="layer_first",
        hicache_host_memory_mode="auto",
    )


def _unified_params(storage, drafts=()):
    return SimpleNamespace(
        page_size=4, mtp_draft_device_pools=drafts, mtp_draft_mamba_pools=()
    )


class TestMtpMhaPhysicalConstruction(CustomTestCase):
    def test_full_token_draft_swa_preserves_capacity_and_physical_rows(self):
        """MTP sidecars keep their capacity override and both draft allocations."""
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

        original_init = MHATokenToKVPoolHost.__init__
        allocated = []

        def unpinned(host, *args, **kwargs):
            kwargs["pin_memory"] = False
            original_init(host, *args, **kwargs)
            allocated.append(host)

        def pool(size, layers, start, heads):
            return MHATokenToKVPool(
                size=size,
                page_size=4,
                dtype=torch.float16,
                head_num=heads,
                head_dim=8,
                layer_num=layers,
                device="cpu",
                enable_memory_saver=False,
                start_layer=start,
                end_layer=start + layers,
            )

        for layout in ("layer_first", "page_first"):
            with self.subTest(layout=layout):
                full = pool(32, 2, 20, 2)
                swa = pool(16, 1, 20, 1)
                first, second = pool(16, 1, 23, 1), pool(16, 1, 24, 1)
                first.host_capacity_tokens = 32
                try:
                    with (
                        patch.object(MHATokenToKVPoolHost, "__init__", unpinned),
                        patch.object(
                            hybrid_pool_assembler,
                            "get_memory",
                            return_value=SimpleNamespace(
                                hicache_ratio=1.0,
                                hicache_size=0,
                                hicache_io_backend="kernel",
                                hicache_mem_layout=layout,
                            ),
                        ),
                        patch.object(
                            hybrid_pool_assembler,
                            "get_parallel",
                            return_value=SimpleNamespace(dcp_enabled=False),
                        ),
                        patch.object(
                            hybrid_pool_assembler,
                            "_get_allocator_type",
                            return_value="default",
                        ),
                    ):
                        group = build_hybrid_swa_group(
                            page_size=4,
                            full_kv_pool=full,
                            swa_kv_pool=swa,
                            full_layer_mapping={0: 0, 2: 1},
                            swa_layer_mapping={1: 0},
                            mtp_swa_full_device_pools=(first, second),
                            transfer_layer_id_max=3,
                        )
                    host = group.get_pool(PoolName.DRAFT_SWA)
                    self.assertEqual(group.get_pool(PoolName.KV).size, 36)
                    self.assertEqual(host.device_capacity_tokens, 32)
                    self.assertEqual(host.size, 76)
                    self.assertEqual((host.start_layer, host.end_layer), (23, 24))
                    self.assertEqual((host.target_layer_num, host.layer_num), (1, 2))
                    self.assertIs(host.device_k_buffers[0], first.k_buffer[0])
                    self.assertIs(host.device_k_buffers[1], second.k_buffer[0])
                    self.assertIs(host.device_v_buffers[0], first.v_buffer[0])
                    self.assertIs(host.device_v_buffers[1], second.v_buffer[0])
                    self.assertEqual(
                        [
                            group.get_entry(PoolName.DRAFT_SWA).layer_mapper(i)
                            for i in (0, 3)
                        ],
                        [0, 1],
                    )
                    self.assertEqual(
                        group.get_entry(PoolName.DRAFT_SWA).packed_draft_device_pools,
                        (second,),
                    )
                finally:
                    for host in allocated:
                        host.destroy()
                    allocated.clear()


# merge-#7 B2 re-home: the window's rewrite of this file dropped the fork's
# hicache-size/Mamba-knob families (entry-314/merge-#6 B2 lineage) and its
# declared-indexer budget case; every seam they probe is verified live in the
# merged assembler. Upstream's sibling cases in these classes are NOT restored
# (B4-audit precedent: byte-identical upstream content stays pruned).
class TestHybridMambaDeclaredIndexer(CustomTestCase):
    """hybrid Mamba + DSA reuses the target's indexer declaration: the KV/Mamba
    stack gains an INDEXER entry whose mirror and layer mapping cover only the
    DSA layers that own index buffers."""

    def setUp(self):
        # Structural CPU tests allocate pageable memory, without CUDA registration.
        self.enterContext(
            patch.object(
                hybrid_pool_assembler,
                "DSAIndexerPoolHost",
                partial(pool_host_dsa.DSAIndexerPoolHost, pin_memory=False),
            )
        )

    def test_explicit_budget_includes_declared_indexer_and_packed_draft(self):
        from sglang.srt.mem_cache.pool_host.mla import (
            MLAHostAllocation,
            MLATokenToKVPoolHost,
        )

        # Meta buffers describe large pools without allocating memory.
        for page_size, skip_middle, packed, shard in (
            (64, False, False, None),
            (64, True, True, None),
            (256, True, True, None),
            (64, True, True, (0, 2)),
            (64, True, True, (1, 2)),
        ):
            with self.subTest(
                page_size=page_size, skip=skip_middle, packed=packed, shard=shard
            ):
                kv_pool = _dsa_pool_stub(layer_num=3, size=256000, shard=shard)
                kv_pool.skip_topk_layers = [False, skip_middle, False]
                kv_pool.page_size = page_size
                drafts = (_dsa_pool_stub(layer_num=1, size=128000),) if packed else ()
                for pool in (kv_pool, *drafts):
                    pool.page_size = page_size
                    pool.kv_buffer = [
                        torch.empty(
                            (pool.size, pool.kv_cache_dim),
                            dtype=pool.store_dtype,
                            device="meta",
                        )
                        for _ in range(pool.layer_num)
                    ]
                    # merge-#6 B2 re-home (#48421): the indexer exposes PAGED
                    # index pages -- one page_size x 132B row per KV page; the
                    # row-per-64-token stub was the pre-#48421 shape and the
                    # packed-buffer validate (host_pool_config._prepare_sidecar)
                    # rejects it.
                    pool.index_key_cache = SimpleNamespace(
                        buffer=[
                            torch.empty(
                                (
                                    0 if skip else pool.size // page_size,
                                    page_size * 132,
                                ),
                                dtype=torch.uint8,
                                device="meta",
                            )
                            for skip in pool.skip_topk_layers
                        ]
                    )
                params = _target_params(drafts, page_size=page_size)
                params.mtp_draft_mamba_pools = ()
                params.token_to_kv_pool_allocator = SimpleNamespace(
                    state_slots=SimpleNamespace(
                        alloc=lambda n: None, free=lambda n: None
                    )
                )
                mamba_pool = _Pool(kv_pool.get_kv_size_bytes() / 9)
                mamba_info = DevicePoolInfo(
                    pool_name=PoolName.MAMBA,
                    indices_from_pool=PoolName.MAMBA,
                    layer_ids=(1, 3),
                    buffer_info=MambaStateBufferInfo(
                        temporal=torch.zeros(2, 9, 4), conv=(torch.zeros(2, 9, 4),)
                    ),
                )
                mamba_pool.get_device_pool_infos = lambda: (mamba_info,)
                assigned = {}

                def dummy_kv_host(**kwargs):
                    assigned["kv"] = kwargs["host_size"]
                    pool = kwargs["kv_pool"]
                    drafts = kwargs["mtp_draft_device_pools"]
                    # The real MLA host mirrors the per-rank layer share, the
                    # same count the budget fraction takes from the device pool.
                    layers = pool.layer_num
                    if pool.layer_shard_enabled:
                        layers = -(-layers // pool.layer_shard_size)
                    width = pool.kv_cache_dim
                    return MLATokenToKVPoolHost(
                        MLAHostAllocation(
                            dtype=pool.store_dtype,
                            kv_lora_rank=pool.kv_lora_rank,
                            qk_rope_head_dim=pool.qk_rope_head_dim,
                            kv_cache_dim=width,
                            size_per_token=width
                            * pool.store_dtype.itemsize
                            * (layers + len(drafts)),
                            draft_layer_num=len(drafts),
                        ),
                        host_to_device_ratio=1,
                        host_size=kwargs["host_size"],
                        page_size=kwargs["page_size"],
                        layout="page_first",
                        pin_memory=False,
                        device_capacity_tokens=pool.size,
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                        target_layer_num=layers,
                    )

                real_indexer_host = pool_host_dsa.DSAIndexerPoolHost

                def dummy_indexer_host(
                    decl, anchor_host, *, allocator_type, packed_draft_device_pools=()
                ):
                    return real_indexer_host(
                        decl=decl,
                        anchor_host=anchor_host,
                        packed_draft_device_pools=packed_draft_device_pools,
                        allocator_type=allocator_type,
                        pin_memory=False,
                        is_dummy=True,
                    )

                def dummy_mamba_host(pool, mamba_info, *, host_size, **kwargs):
                    assigned["mamba"] = host_size
                    return SimpleNamespace(layer_num=2, can_use_write_back_jit=False)

                with (
                    get_context().override_server_args(
                        hicache_size=100,
                        hicache_ratio=1,
                        hicache_mem_layout="page_first",
                        hicache_host_memory_mode="cache",
                    ),
                    patch.object(
                        hybrid_pool_assembler, "build_kv_host_pool", dummy_kv_host
                    ),
                    patch.object(
                        pool_host_dsa, "DSAIndexerPoolHost", dummy_indexer_host
                    ),
                    patch.object(MLATokenToKVPoolHost, "clear", return_value=None),
                    patch.object(real_indexer_host, "clear", return_value=None),
                    patch.object(
                        hybrid_pool_assembler, "build_mamba_host_pool", dummy_mamba_host
                    ),
                    patch.object(
                        hybrid_pool_assembler, "HybridCacheController", MagicMock()
                    ),
                    patch.object(
                        hybrid_pool_assembler,
                        "_get_allocator_type",
                        return_value="default",
                    ),
                ):
                    # merge-#6 B3 retarget: build_hybrid_mamba_stack now takes
                    # the root pool (prepare_host_pool_config derives the
                    # declared sidecars via _host_pool_infos) and the MLA
                    # fraction rides _kv_budget_index_bytes(config); the fork's
                    # decls= / use_mla= kwargs are gone.
                    group, _, _ = hybrid_pool_assembler.build_hybrid_mamba_stack(
                        params=params,
                        kv_pool=kv_pool,
                        mamba_pool=mamba_pool,
                        full_layer_mapping={0: 0, 2: 1, 4: 2},
                        start_layer=0,
                        load_cache_event=None,
                        storage_backend=None,
                    )
                kv = group.entry_map[PoolName.KV].host_pool
                indexer = group.entry_map[PoolName.INDEXER].host_pool
                combined_row = kv.size_per_token + indexer.size_per_token
                total = kv.size * combined_row + assigned["mamba"] * 1e9
                # merge-#6 B6 UNION-RE-ANCHOR (entries 219/317): upstream's
                # #47714 narrowing of _kv_budget_index_bytes to KEY_ROWS
                # ("DSA indexers sit on top") put the paged index host bytes
                # UNACCOUNTED above --hicache-size -- 106.9 GB against this
                # 100 GB ceiling -- disproving any "accounted elsewhere"
                # premise. The fork's wider reservation is restored as
                # _reserve_declared_indexer_bytes alongside the #47714 block;
                # the ceiling contract this test pins stands UNWEAKENED.
                # Existing host allocation rounds up by at most one page.
                self.assertLessEqual(total, 100 * 1e9 + page_size * combined_row)
                self.assertGreater(total, 100 * 1e9 - page_size * combined_row)
                self.assertAlmostEqual(assigned["mamba"], 10.0)
                self.assertLess(assigned["kv"], 90.0)


class TestDevicePoolPlanning(CustomTestCase):
    def test_rejects_invalid_sources_and_duplicate_names_before_allocation(self):
        pool = _dsa_pool_stub(layer_num=2)
        kv, indexer = pool.get_device_pool_infos()
        cases = (
            (
                (
                    kv,
                    msgspec.structs.replace(
                        indexer, indices_from_pool=PoolName.INDEXER
                    ),
                ),
                "indices_from_pool",
            ),
            ((indexer,), "primary KV"),
            ((kv, indexer, indexer), "duplicate"),
        )
        for infos, error in cases:
            with self.subTest(error=error):
                pool.get_device_pool_infos = lambda: infos
                with self.assertRaisesRegex(ValueError, error):
                    prepare_host_pool_config(
                        root=pool,
                        full_layer_mapping={0: 0, 1: 1},
                        transfer_layer_id_max=2,
                        transfer_page_size=64,
                    )


class TestHostPoolPreflight(CustomTestCase):
    """Malformed device inputs must fail before reserving host memory."""



class _Pool:
    def __init__(self, kv_bytes):
        self._kv_bytes = kv_bytes
        # merge-#6 B2 re-home (#48421): _split_hicache_size prices device
        # pools through the host_capacity_bytes attribute every real device
        # pool carries (memory_pool.py); None means "no host cap, fall back
        # to the device bytes" -- the read stays identical for this stub.
        self.host_capacity_bytes = None

    def get_kv_size_bytes(self):
        return self._kv_bytes


class _DevicePool(_Pool):
    def __init__(self, kv_bytes, size):
        super().__init__(kv_bytes)
        self.size = size


def _fake_mamba_pool(*, slots, layers, conv_shapes, temporal_shape, itemsize):
    """A device MambaPool as MambaPoolHost.get_size_per_token reads it."""
    dtype = SimpleNamespace(itemsize=itemsize)
    cache = SimpleNamespace(
        conv=[
            SimpleNamespace(shape=(layers, slots) + shape, dtype=dtype)
            for shape in conv_shapes
        ],
        temporal=SimpleNamespace(shape=(layers, slots) + temporal_shape, dtype=dtype),
    )
    per_slot = (
        sum(math.prod(conv.shape[2:]) * conv.dtype.itemsize for conv in cache.conv)
        + math.prod(cache.temporal.shape[2:]) * cache.temporal.dtype.itemsize
    ) * layers
    pool = _DevicePool(slots * per_slot, slots)
    pool.mamba_cache = cache
    cache.extra_checkpoint_buffers = ()
    pool.get_device_pool_infos = lambda: (SimpleNamespace(buffer_info=cache),)
    pool.num_mamba_layers = layers
    return pool


def _glm_mamba_pool(slots=160):
    # GLM-5.3-Flash KDA checkpoint: 35 layers x (36,864 B conv + 524,288 B ssm).
    return _fake_mamba_pool(
        slots=slots,
        layers=35,
        conv_shapes=((4, 4608),),
        temporal_shape=(16, 128, 128),
        itemsize=2,
    )


class TestHicacheMambaSizeKnob(CustomTestCase):
    """--hicache-mamba-size-gb resolved in the assembler against fake device pools."""

    def _publish(self, **overrides):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        publish(ServerArgs(model_path="dummy", **overrides), role="scheduler")
        self.addCleanup(reset_context)

    def test_bytes_per_slot_mirrors_mamba_pool_host(self):
        self.assertEqual(_mamba_host_bytes_per_slot(_glm_mamba_pool()), 19_640_320)

    def test_bytes_per_slot_include_packed_draft_and_side_states(self):
        def pool(layers):
            return _fake_mamba_pool(
                slots=8,
                layers=layers,
                conv_shapes=((2,),),
                temporal_shape=(4,),
                itemsize=2,
            )

        target, draft = pool(2), pool(1)
        target.mamba_cache.extra_checkpoint_buffers = (torch.zeros(8, 3),)
        draft.mamba_cache.extra_checkpoint_buffers = (
            torch.zeros(8, 2, dtype=torch.int64),
        )
        self.assertEqual(_mamba_host_bytes_per_slot(target), 36)
        self.assertEqual(_mamba_host_bytes_per_slot(target, (draft,)), 64)

    def test_explicit_gigabytes_take_the_remainder_from_kv(self):
        self._publish(hicache_size=32)
        kv_pool = _DevicePool(7_920 * 1_114_112, 1_114_112)  # 7,920 B per token
        params = SimpleNamespace(
            chunked_prefill_size=4096, req_to_token_pool=SimpleNamespace(size=8)
        )

        kv_shares, mamba_gb, split = _resolve_hicache_mamba_split(
            knob=14.0, kv_pools=(kv_pool,), mamba_pool=_glm_mamba_pool(), params=params
        )

        self.assertEqual(kv_shares, (18.0,))
        self.assertEqual(mamba_gb, 14.0)
        self.assertEqual(split.mode, "explicit")
        self.assertEqual(split.slots, int(14e9 // 19_640_320))
        self.assertGreaterEqual(split.coverage, 1.0)

    def test_auto_keeps_kv_pools_proportional_among_themselves(self):
        self._publish(hicache_size=32)
        full_kv_pool = _DevicePool(3 * 10**9, 1_000_000)
        swa_kv_pool = _DevicePool(1 * 10**9, 1_000_000)
        params = SimpleNamespace(
            chunked_prefill_size=4096, req_to_token_pool=SimpleNamespace(size=4)
        )

        kv_shares, mamba_gb, split = _resolve_hicache_mamba_split(
            knob="auto",
            kv_pools=(full_kv_pool, swa_kv_pool),
            mamba_pool=_glm_mamba_pool(),
            params=params,
        )

        self.assertEqual(split.mode, "auto")
        self.assertAlmostEqual(kv_shares[0], 3 * kv_shares[1])
        self.assertAlmostEqual(sum(kv_shares) + mamba_gb, 32.0)
        self.assertGreaterEqual(split.coverage, 1.0)
        self.assertGreaterEqual(split.slots, math.ceil(split.kv_tokens / 4096) + 4 * 4)


class TestMambaHostCoverageLine(CustomTestCase):
    """The boot line is informational: mocks skip it, real sizes log it."""

    _LOGGER = "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler"

    def _publish(self, **overrides):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        publish(ServerArgs(model_path="dummy", **overrides), role="scheduler")
        self.addCleanup(reset_context)

    def test_mock_params_and_pools_skip_the_line(self):
        # Assembly under MagicMock params and a patched MambaPoolHost: no
        # TypeError, no line.
        with self.assertNoLogs(self._LOGGER, level="INFO"):
            _log_mamba_host_coverage(
                kv_host_pool=MagicMock(),
                mamba_host_pool=MagicMock(),
                params=MagicMock(),
                split=None,
            )

    def test_real_sizes_log_the_production_line(self):
        self._publish(hicache_size=32)
        params = SimpleNamespace(
            chunked_prefill_size=4096, req_to_token_pool=SimpleNamespace(size=8)
        )
        with self.assertLogs(self._LOGGER, level="WARNING") as logs:
            _log_mamba_host_coverage(
                kv_host_pool=SimpleNamespace(size=2_680_896),
                mamba_host_pool=SimpleNamespace(size=565),
                params=params,
                split=None,
            )
        # The GLM-5.3-Flash TP4 boot line at the default split.
        self.assertEqual(len(logs.records), 1)
        self.assertIn(
            "HiCache host split (proportional): host mamba slots 565 cover "
            "2183168 tokens at one checkpoint per 4096-token chunk; KV host "
            "tier 2680896 tokens (coverage 82%)",
            logs.output[0],
        )
        self.assertIn("--hicache-mamba-size-gb", logs.output[0])


class TestBuildPoolEntryCallSites(CustomTestCase):
    """`build_pool_entry` is keyword-only; a stale kwarg name only fails at runtime.

    The QSA indexer and QSA draft sidecars need a GPU to reach, so guard their
    call sites statically instead.
    """

    def test_every_call_site_uses_signature_keywords(self):
        import ast
        import inspect

        allowed = set(inspect.signature(build_pool_entry).parameters)
        source = inspect.getsource(hybrid_pool_assembler)
        tree = ast.parse(source)
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id == "build_pool_entry"):
                continue
            self.assertEqual(node.args, [], "build_pool_entry is keyword-only")
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in allowed:
                    offenders.append((node.lineno, kw.arg))
        self.assertEqual(offenders, [], f"unknown kwargs; expected one of {allowed}")


class TestMambaHostShare(CustomTestCase):
    def test_host_capacity_excludes_speculative_scratch(self):
        """Spec verify scratch is device-only; counting it inflated the Mamba host share."""
        pool = MambaPool(
            size=8,
            spec_state_size=8,
            cache_params=InklingConvCacheParams(
                shape=InklingConvStateShape(conv=[(2, 2)], temporal=(2, 2, 2)),
                layers=[0],
                dtype=InklingStateDType(conv=torch.float32, temporal=torch.float32),
            ),
            mamba_layer_ids=[0],
            speculative_num_draft_tokens=4,
            device="cpu",
        )

        self.assertEqual(
            pool.host_capacity_bytes,
            pool.mamba_cache.conv[0].nbytes + pool.mamba_cache.temporal.nbytes,
        )
        self.assertLess(pool.host_capacity_bytes, pool.get_kv_size_bytes())




class TestHostLoadEvictsTheTargetWindowOnly(CustomTestCase):
    """A host load of the target window evicts only the target's shortfall:
    its demand names the target alone, so a fused draft's own window, which a
    target load never writes, keeps its entries."""

    def test_a_short_target_beside_a_draft_window(self):
        evicted = []
        allocator = SimpleNamespace(
            storage=SimpleNamespace(
                plan=SimpleNamespace(
                    primary_window=lambda: SimpleNamespace(name="window_4096")
                )
            ),
            target_window_pool=lambda: "window_4096",
            swa_available_size=lambda: 10,
            window_pool_names=lambda: ("window_4096", "window_128"),
        )
        cache = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            evict_for_alloc=lambda params: evicted.append(params),
        )
        hybrid_pool_assembler._evict_swa_for_device_alloc(cache, 16)
        # The cache measures the shortfall on the target's own room.
        self.assertEqual(len(evicted), 1)
        self.assertEqual(evicted[0].window_tokens, {"window_4096": 16})


if __name__ == "__main__":
    unittest.main()
