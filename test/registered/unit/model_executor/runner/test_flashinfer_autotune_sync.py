"""FlashInfer autotune must reach the same tactics on every TP rank.

Without a cross-rank reduction each rank's ``argmin`` follows local timing noise
(measured: 20/20 tuned MoE shapes diverged across 4 ranks on gpt-oss-120b). The
reduction holds only if ranks also enter tuning with the same cache, so these
cover that gate and the digest it decides on.
"""
# Folded at merge-#8 B2: upstream's TestAutotuneCachePhases draft-scope fix-ups
# (is_draft_worker, the flashinfer_autotune_root cleanup) and the
# TestAutotuneProfileReplays class are present; only the get_resources import was
# missing and is re-plant-wired here. The fork's gate/digest rewrite is PRESERVED.

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=22, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import json
import multiprocessing
import os
import sys
import tempfile
import threading
import traceback
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from sglang.srt.model_executor.runner import base_runner
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    _autotune_cache_digest,
    _autotune_tactic_sync_group,
    _drop_diverged_autotune_cache,
    autotune_dummy_input_ids,
)
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.test.test_utils import CustomTestCase, find_available_port

ENV = {"flashinfer_version": "0.6.17", "gpu": "NVIDIA GB300"}


def _gate_worker(rank, world_size, master_port, cache_paths, writer):
    """Run the entry gate on one rank per cache; report which caches survived."""
    try:
        os.environ.update(
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            MASTER_ADDR="localhost",
            MASTER_PORT=str(master_port),
        )
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        kept = []
        for cache_path in cache_paths:
            _drop_diverged_autotune_cache(Path(cache_path), dist.group.WORLD, ENV)
            kept.append(Path(cache_path).is_file())
        writer.send(("ok", kept))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        writer.send(("error", f"{e}"))
    finally:
        writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


class TestAutotuneTacticSyncGroup(CustomTestCase):
    def test_single_rank_has_nobody_to_agree_with(self):
        # A 1-rank group would add a collective per tactic for no agreement.
        tp_group = SimpleNamespace(world_size=1, cpu_group=object())
        self.assertIsNone(_autotune_tactic_sync_group(tp_group))


class TestMegaMoEAutotuneStartup(CustomTestCase):
    def test_context_bridges_profile_limits(self):
        from sglang.srt.layers.moe import flashinfer_megamoe_autotune as mega_autotune

        runner = SimpleNamespace(
            device="cuda",
            forward_stream=Mock(),
            max_decode_logits_rows=Mock(),
            decode_num_tokens_per_req=Mock(),
            max_running_requests=256,
            is_draft_worker=False,
        )
        general = Mock(side_effect=lambda *_args, **_kwargs: nullcontext())
        modules = {
            "flashinfer": SimpleNamespace(autotune_v2=lambda **_: nullcontext()),
            "flashinfer.autotuner": SimpleNamespace(
                AutoTuner=SimpleNamespace(
                    get=lambda: SimpleNamespace(
                        # Stub sync (merge-#7 B2): the newer flashinfer calls
                        # these positionally-or-not at all; stay arg-shape agnostic.
                        get_namespaced_records=lambda *_: {},
                        load_configs=lambda *_, **__: None,
                        save_configs=lambda *_, **__: None,
                        publish_namespaced_records=lambda *_: None,
                        # merge-#8 v2: the cache-disabled startup clears the
                        # file-loaded tactics under the tuner's own lock.
                        _lock=threading.Lock(),
                        _file_configs={},
                        _file_config_policies={},
                        _file_config_selections={},
                    )
                ),
                _collect_metadata=lambda: ENV,
                autotune=general,
                get_autotune_process_group=lambda: None,
                set_autotune_process_group=lambda _: None,
            ),
            "sglang.srt.layers.logits_processor": SimpleNamespace(
                autotune_dummy_run_mode=lambda **_: nullcontext()
            ),
        }
        # The resolved chunk size is already per DP rank. Disabled chunking
        # uses the scheduler's prefill ceiling; skip-op suppresses the bridge.
        # (chunk, skip, draft, graph rows, maximum MTP width, decode, prefill)
        cases = [
            (4096, False, False, 128 * 6, 6, 256 * 6, 4096),
            (-1, False, False, 8192, 6, 8192, 16384),
            (4096, False, False, 4096, 32, 8192, 4096),
            (4096, True, False, 128 * 6, 6, None, None),
            (4096, False, True, 128 * 6, 6, None, None),
        ]
        previous = mega_autotune._active_context
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "rank.json"
            for chunk_size, skip, draft, graph_rows, width, decode, prefill in cases:
                runner.is_draft_worker = draft
                runner.max_decode_logits_rows.return_value = graph_rows
                runner.decode_num_tokens_per_req.return_value = width
                skip_ops = {"flashinfer_megamoe"} if skip else set()
                with (
                    self.subTest(chunk_size=chunk_size, skip=skip, draft=draft),
                    # merge-#8 v2: uses_flashinfer_managed_autotune_cache() lost
                    # the fork's megamoe early-return, so the derived
                    # max_world_size is read on this path now; state it (the
                    # publication itself only happens in a booted process).
                    get_parallel().override(
                        tp_group=SimpleNamespace(world_size=1), max_world_size=1
                    ),
                    patch.dict(sys.modules, modules),
                    patch.dict(
                        os.environ,
                        SGLANG_FLASHINFER_AUTOTUNE_CACHE="1",
                    ),
                    patch.multiple(
                        autotune,
                        flashinfer_autotune_cache_path=lambda _: cache_path,
                        get_flashinfer_autotune_skip_ops=lambda *_: skip_ops,
                        get_exec=lambda: SimpleNamespace(
                            moe=SimpleNamespace(moe_runner_backend="flashinfer_megamoe")
                        ),
                        get_eager_max_batch_size=lambda bs: bs,
                        max_speculative_num_draft_tokens=lambda: width,
                        max_prefill_buffer_tokens=lambda: max(chunk_size, 0),
                        get_schedule=lambda: SimpleNamespace(max_prefill_tokens=16384),
                    ),
                    patch.object(
                        autotune.torch.cuda,
                        "current_stream",
                        return_value=Mock(),
                    ),
                    patch.object(
                        autotune.torch,
                        "get_device_module",
                        return_value=SimpleNamespace(stream=lambda _: nullcontext()),
                    ),
                ):
                    general.reset_mock()
                    with autotune.flashinfer_autotune_context(
                        runner, run_lm_head=False
                    ):
                        general.assert_called_once_with(
                            True,
                            cache=None,
                            skip_ops=skip_ops,
                            # merge-#8 v2: the replay-count knob is forwarded
                            # uniformly; unset env reads None.
                            cuda_graph_profile_replays=None,
                        )
                        context = mega_autotune._active_context
                        if prefill is None:
                            self.assertIs(context, previous)
                        else:
                            self.assertIsNot(context, previous)
                            runner.max_decode_logits_rows.assert_called_with()
                            runner.decode_num_tokens_per_req.assert_called_with(
                                num_draft_tokens=width
                            )
                            self.assertEqual(context.decode_num_tokens, decode)
                            self.assertEqual(context.prefill_num_tokens, prefill)
                    self.assertIs(mega_autotune._active_context, previous)

            # Cache-disabled startups in the same second must still write to
            # different files, even if they use the same device and rank.
            with (
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, SGLANG_FLASHINFER_AUTOTUNE_CACHE="0"),
                patch.multiple(
                    autotune,
                    flashinfer_autotune_cache_path=lambda _: cache_path,
                    get_flashinfer_autotune_skip_ops=lambda *_: set(),
                    get_exec=lambda: SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="triton")
                    ),
                ),
                patch.object(autotune.datetime, "datetime") as clock,
                patch.object(
                    autotune.torch.cuda, "current_stream", return_value=Mock()
                ),
                patch.object(
                    autotune.torch,
                    "get_device_module",
                    return_value=SimpleNamespace(stream=lambda _: nullcontext()),
                ),
            ):
                clock.now.return_value.strftime.return_value = "20260922_010000"
                paths = []
                for _ in range(2):
                    with autotune.flashinfer_autotune_context(
                        runner, run_lm_head=False
                    ):
                        paths.append(Path(general.call_args.kwargs["cache"]))
                self.assertNotEqual(*paths)
                for path in paths:
                    self.assertEqual(path.parent, cache_path.parent / "runs")
                    self.assertTrue(path.name.startswith("rank.20260922_010000."))


class TestAutotuneCacheDigest(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _write(self, name: str, configs) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(configs))
        return path

    def _digest(self, path: Path, env=ENV) -> str:
        return _autotune_cache_digest(path, env)

    def test_unusable_caches_read_as_empty(self):
        # Files yielding no loadable entries must digest alike, whichever way
        # they are unusable; a non-dict also has to not raise.
        self.assertEqual(self._digest(self.dir / "absent.json"), "")
        corrupt = self.dir / "corrupt.json"
        corrupt.write_text("{not json")
        self.assertEqual(self._digest(corrupt), "")
        self.assertEqual(self._digest(self._write("null.json", None)), "")
        self.assertEqual(self._digest(self._write("list.json", [])), "")

    def test_metadata_stamp_decides_whether_entries_load(self):
        # Equal tactics, different stamps: one rank loads them, the other
        # ignores the file.
        rank0 = self._write("rank0.json", {"_metadata": {"cublas": "12.8"}, "op": 7})
        rank1 = self._write("rank1.json", {"_metadata": {"cublas": "12.9"}, "op": 7})
        self.assertNotEqual(self._digest(rank0), self._digest(rank1))

    def test_environment_is_part_of_the_load_decision(self):
        # Same file, drifted environment on one rank: that rank loads nothing.
        cache = self._write("rank.json", {"_metadata": {"cublas": "12.8"}, "op": 7})
        self.assertNotEqual(
            self._digest(cache), self._digest(cache, {**ENV, "gpu": "NVIDIA B200"})
        )

    def test_disjoint_shape_sets_digest_alike_when_env_matches(self):
        # The consistency requirement is that every rank agrees on whether it
        # would load its cache under the current env -- not on the tactic
        # entries themselves. Under EP the per-rank shape sets are legitimately
        # disjoint, and the digest must let those caches through so tactics
        # survive across boots.
        meta = {"_metadata": {"cublas": "12.8"}}
        rank0 = self._write("rank0.json", {**meta, "shape_(192, 2304, 320)": "tac_a"})
        rank1 = self._write("rank1.json", {**meta, "shape_(64, 2304, 320)": "tac_b"})
        self.assertEqual(self._digest(rank0), self._digest(rank1))


class TestDropDivergedAutotuneCache(CustomTestCase):
    """The gate itself, over a real gloo group and real files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _run_gate(self, scenarios) -> list:
        """Gate each scenario's per-rank caches in one spawn; return what each
        rank kept, per scenario."""
        world_size = len(scenarios[0])
        port = find_available_port(23456)
        ctx = multiprocessing.get_context("spawn")
        procs, readers = [], []
        for rank in range(world_size):
            paths = []
            for index, per_rank_configs in enumerate(scenarios):
                path = self.dir / f"scenario{index}_rank{rank}.json"
                path.write_text(json.dumps(per_rank_configs[rank]))
                paths.append(str(path))
            reader, writer = ctx.Pipe(duplex=False)
            proc = ctx.Process(
                target=_gate_worker,
                args=(rank, world_size, port, paths, writer),
            )
            proc.start()
            writer.close()
            procs.append(proc)
            readers.append(reader)
        results = [r.recv() for r in readers]
        for proc in procs:
            proc.join(timeout=120)
        for status, value in results:
            self.assertEqual(status, "ok", msg=value)
        return [list(kept) for kept in zip(*(value for _, value in results))]

    # merge-#6 B2 re-home: the take-upstream adopted the nested-scenarios
    # helper; these stack-owned gates (entry-304 era) were left in the old
    # one-scenario-per-call shape and KeyErred (the b3 "gloo-teardown"
    # hand-off). One scenario now travels as a one-element scenario list.

    def test_matching_caches_are_kept(self):
        entries = {"_metadata": {"cublas": "12.8"}, "op": 7}
        self.assertEqual(self._run_gate([[entries, entries]]), [[True, True]])

    def test_caches_diverging_only_in_metadata_are_dropped(self):
        # Same desync, reached through the stamp instead of the tactics.
        self.assertEqual(
            self._run_gate(
                [
                    [
                        {"_metadata": {"cublas": "12.8"}, "op": 7},
                        {"_metadata": {"cublas": "12.9"}, "op": 7},
                    ]
                ]
            ),
            [[False, False]],
        )

    def test_matching_caches_are_kept_and_diverged_ones_dropped_everywhere(self):
        # merge-#6 B2: upstream's fold adopted, re-pinned to the fork-retained
        # digest (flashinfer_autotune.py digests the LOAD DECISION -- stamp +
        # env -- not the tactic entries, so the diverged scenario must differ
        # in the stamp; same key/op-value differences are what EP disjoint
        # shapes look like and are kept by design, see
        # test_disjoint_shape_sets_with_matching_env_are_kept). One spawn
        # carrying both scenarios still pins upstream's structural point: a
        # kept-true rank in one scenario cannot shadow a diverged drop in the
        # other -- a rank that kept a diverged cache would skip profiles its
        # peer still runs.
        matching = {"_metadata": {"cublas": "12.8"}, "op": 7}
        diverged = {"_metadata": {"cublas": "12.9"}, "op": 7}
        kept = self._run_gate([[matching, matching], [diverged, matching]])
        self.assertEqual(kept, [[True, True], [False, False]])

    def test_disjoint_shape_sets_with_matching_env_are_kept(self):
        # EP shards experts across ranks, so each rank tunes a different set of
        # MoE shapes. Both caches load fine under the same env (each rank's
        # tactics are only for shapes it owns), so the gate must keep them.
        # Digesting file bytes would drop the caches every boot and re-tune.
        meta = {"_metadata": {"cublas": "12.8"}}
        self.assertEqual(
            self._run_gate(
                [
                    [
                        {**meta, "shape_(192, 2304, 320)": "tactic_a"},
                        {**meta, "shape_(64, 2304, 320)": "tactic_b"},
                    ]
                ]
            ),
            [[True, True]],
        )


VOCAB = 163840


def _ids_seen_by_the_tuned_forward(buffers, *, batch_size: int) -> torch.Tensor:
    seen = []
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(
            canary_manager=None, model_config=SimpleNamespace(vocab_size=VOCAB)
        ),
        _dummy_run=lambda **kw: seen.append(kw["buffers"].input_ids.clone()),
    )
    with patch.object(
        base_runner, "run_flashinfer_autotune_forward", lambda mr, fn, **kw: fn()
    ):
        BaseRunner._flashinfer_autotune(runner, buffers=buffers, batch_size=batch_size)
    return seen[0]


class TestAutotuneDummyInputIds(CustomTestCase):
    """The dummy forward must not tune on identical rows.

    The static dummy buffers are zero-filled, so every row embedded token 0 and
    the MoE router sent all rows to the same experts; FlashInfer ranked its MoE
    tactics on that pattern, and the picks were slower on real decode batches.
    """

    def test_tuned_forward_sees_distinct_in_vocab_rows(self):
        buffers = SimpleNamespace(input_ids=torch.zeros(56, dtype=torch.int64))
        ids = _ids_seen_by_the_tuned_forward(buffers, batch_size=56)
        self.assertEqual(ids.unique().numel(), 56)
        self.assertTrue(bool((ids >= 0).all()) and bool((ids < VOCAB).all()))
        # The decode graph runner captures from these buffers afterwards.
        self.assertTrue(bool((buffers.input_ids == 0).all()))

    def test_every_rank_tunes_on_the_same_rows(self):
        # Ranks reduce their timings per tactic, so they must profile the same routes.
        runs = [
            _ids_seen_by_the_tuned_forward(
                SimpleNamespace(input_ids=torch.zeros(56, dtype=torch.int64)),
                batch_size=56,
            )
            for _ in range(2)
        ]
        self.assertTrue(torch.equal(runs[0], runs[1]))

    def test_buffer_is_zeroed_when_the_forward_fails(self):
        ids = torch.zeros(8, dtype=torch.int64)
        with self.assertRaises(RuntimeError):
            with autotune_dummy_input_ids(ids, vocab_size=VOCAB):
                raise RuntimeError("tuning failed")
        self.assertTrue(bool((ids == 0).all()))

    def test_more_rows_than_vocab_stay_in_vocab(self):
        ids = torch.zeros(20, dtype=torch.int64)
        with autotune_dummy_input_ids(ids, vocab_size=8):
            self.assertTrue(bool((ids < 8).all()))
            self.assertEqual(ids.unique().numel(), 8)


EXTEND_TOKENS = 16384
EXTEND_SEQS = 256


def _ids_seen_by_the_extend_forward(
    *, buffers_box: list | None = None, fail_forward: bool = False
) -> torch.Tensor:
    """Run the EXTEND autotune pass on a fake runner; return ids at the forward."""
    seen = []

    def _dummy_run(**kw):
        ids = kw["buffers"].input_ids
        if buffers_box is not None:
            buffers_box.append(ids)
        seen.append(ids.clone())
        if fail_forward:
            raise RuntimeError("tuning failed")

    runner = SimpleNamespace(
        model_runner=SimpleNamespace(
            canary_manager=None,
            # Stub sync (merge-#7 B2): the merged extend pass probes the
            # model-owned autotune_prefill_kernels hook first; an arbitrary
            # model without it keeps this pin on the dummy-forward path.
            model=object(),
            model_config=SimpleNamespace(vocab_size=VOCAB),
            is_generation=True,
            is_draft_worker=False,
            req_to_token_pool=SimpleNamespace(size=EXTEND_SEQS, row_width=8192),
            attn_backend=SimpleNamespace(extend_dummy_seqs_capped_by_req_pool=True),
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
    return seen[0]


class TestExtendAutotuneDummyInputIds(CustomTestCase):
    """The entry-176 EXTEND pass must tune on the same seeded rows (#45543).

    Its dummy buffers are allocated fresh and zero-filled, so without the
    helper every row of the prefill-shaped dummy embedded token 0, the MoE
    router sent them all to the same experts, and FlashInfer ranked the
    extend-bucket tactics — now cached under the v2_default key (#44514) —
    on a pattern no real prefill produces. The pass must reuse the decode
    pass's helper, not a second implementation.
    """

    def test_extend_pass_tunes_on_distinct_in_vocab_rows(self):
        box = []
        ids = _ids_seen_by_the_extend_forward(buffers_box=box)
        self.assertEqual(ids.numel(), EXTEND_TOKENS)
        self.assertEqual(ids.unique().numel(), EXTEND_TOKENS)
        self.assertTrue(bool((ids >= 0).all()) and bool((ids < VOCAB).all()))
        # The pass frees its buffers when tuning ends; they are released zeroed.
        self.assertTrue(bool((box[0] == 0).all()))

    def test_extend_pass_uses_the_same_seeded_ids_as_the_helper(self):
        # A divergent second seeding implementation would silently retune on a
        # different (or per-rank-inconsistent) route pattern.
        expected = torch.zeros(EXTEND_TOKENS, dtype=torch.int64)
        with autotune_dummy_input_ids(expected, vocab_size=VOCAB):
            reference = expected.clone()
        self.assertTrue(torch.equal(_ids_seen_by_the_extend_forward(), reference))

    def test_extend_pass_every_rank_tunes_on_the_same_rows(self):
        # Ranks reduce their timings per tactic, so they must profile the same routes.
        runs = [_ids_seen_by_the_extend_forward() for _ in range(2)]
        self.assertTrue(torch.equal(runs[0], runs[1]))
        self.assertEqual(runs[0].unique().numel(), EXTEND_TOKENS)

    def test_extend_buffers_zeroed_when_the_forward_fails(self):
        box = []
        with self.assertRaises(RuntimeError):
            _ids_seen_by_the_extend_forward(buffers_box=box, fail_forward=True)
        self.assertTrue(bool((box[0] == 0).all()))


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneCachePhases(CustomTestCase):
    """Loaded target tactics survive draft warmup, unless cache reuse is off."""

    def test_target_and_draft_cache_reuse(self):
        from flashinfer.autotuner import AutoTuner, _collect_metadata

        tuner = AutoTuner.get()
        tuner.clear_cache()
        self.addCleanup(tuner.clear_cache)
        runner = SimpleNamespace(
            device="cuda", forward_stream=torch.cuda.Stream(), is_draft_worker=False
        )
        # The process-wide store decision this target records.
        self.addCleanup(setattr, get_resources(), "flashinfer_autotune_root", None)
        with tempfile.TemporaryDirectory() as directory:
            target, draft = (
                Path(directory) / name for name in ("target.json", "draft.json")
            )
            for path, key, tactic in (
                (target, "target_prefill", 7),
                (draft, "draft_decode", 3),
            ):
                path.write_text(
                    json.dumps(
                        {"_metadata": _collect_metadata(), key: ["TestRunner", tactic]}
                    )
                )
            with (
                # The per-rank JSON cache, which multi-rank and MegaMoE keep.
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    side_effect=[target, draft, draft],
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    self.assertEqual(
                        tuner._file_configs["target_prefill"], ("TestRunner", 7)
                    )
                # No profiling: this models a restart that loads tactics from disk.
                self.assertFalse(tuner.profiling_cache)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    pass
                saved = json.loads(draft.read_text())
                self.assertEqual(saved["target_prefill"], ["TestRunner", 7])
                self.assertEqual(saved["draft_decode"], ["TestRunner", 3])
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertNotIn("target_prefill", tuner._file_configs)
                    self.assertNotIn("draft_decode", tuner._file_configs)


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneProfileReplays(CustomTestCase):
    """SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS is forwarded uniformly to autotune."""

    def test_replays_forwarded_to_autotune(self):
        import contextlib

        import flashinfer.autotuner as fi_autotuner

        seen = []

        @contextlib.contextmanager
        def fake_autotune(*args, **kwargs):
            if "cuda_graph_profile_replays" in kwargs:
                seen.append(kwargs["cuda_graph_profile_replays"])
            yield

        orig_capture_stream = torch.cuda.graph.default_capture_stream
        torch.cuda.graph.default_capture_stream = None
        self.addCleanup(
            setattr, torch.cuda.graph, "default_capture_stream", orig_capture_stream
        )

        runner = SimpleNamespace(
            device="cuda",
            forward_stream=torch.cuda.Stream(),
            is_draft_worker=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "tactics.json"
            with (
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    return_value=cache_path,
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                patch.object(fi_autotuner, "autotune", side_effect=fake_autotune),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        20
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        None
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
        self.assertEqual(seen, [20, None])


if __name__ == "__main__":
    unittest.main()
