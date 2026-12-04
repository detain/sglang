"""
Unit test for --file-storage-path reaching the file HiCache backend through
HiCacheController._generate_storage_config, which every storage attach uses.

merge-#7 B2 wave FOLD (marker: TOOK-UPSTREAM-WHOLE-FILE after region-unions
split code): this restores the fork body from
dossier replant/test_registered_unit_mem_cache_test_hicache_file_storage_path_unit.py.ours-dropped.txt.
The upstream variant this displaced asserts env-wins-over-flag; the live
resolver (hicache_storage.py, stack entry 253: "the --file-storage-path flag
(extra_config) outranks the env var") and the fork's precedence table agree,
so the fork body -- which drives the REAL controller seam rather than an
_inject mirror of it -- is the honest coverage for this tree. Upstream's
non-conflicting cases (unset -> /tmp/hicache, flag routed) are subsumed by
the precedence table. Pure CPU test; no server, no CUDA.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_file_storage_path_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import HiCacheFile
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import CustomTestCase


def _resolve_file_backend_dir(flag, env, extra):
    fields = {"file_storage_path": flag} if flag else {}
    with (
        get_context().override_server_args(**fields),
        # The #41187 DCP merge-era widened HiCacheStorageConfig; the file
        # backend resolution under test is DCP-neutral, so pin the new leaves
        # to their full-page (single-shard) values.
        get_parallel().override(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_dcp_rank=0, attn_dcp_size=1
        ),
        envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(env),
    ):
        controller = object.__new__(HiCacheController)
        controller.storage_backend_type = "file"
        # def-surface mirror (merge-#7 B3/B2 lineage, cf.
        # test_hicache_storage_format_tag.py): the merged resolver namespaces
        # storage keys by the LOGICAL dtype carried on the device view, and the
        # page arithmetic reads controller.page_size.
        controller.mem_pool_device = SimpleNamespace(dtype=torch.bfloat16)
        controller.page_size = 2
        controller._build_unified_plan = lambda *_: None
        controller.mem_pool_host = SimpleNamespace(layout="page_first")
        controller.storage_host_pool = SimpleNamespace(storage_format_tag=None)
        # A nonzero CP rank so HiCacheFile does not create the directory.
        controller.get_attn_cp_rank_and_size = lambda: (1, 2)
        controller.enable_storage_metrics = False
        config = controller._generate_storage_config(
            "model", {"file_storage_path": extra} if extra else None
        )
        return HiCacheFile(config).file_path


class TestFileStoragePath(CustomTestCase):
    def test_directory_precedence(self):
        # (--file-storage-path, env var, extra-config key) -> directory used.
        cases = [
            (None, None, None, "/tmp/hicache"),
            ("/flag", None, None, "/flag"),
            (None, "/env", None, "/env"),
            ("/flag", "/env", None, "/flag"),
            ("/flag", "/env", "/extra", "/extra"),
        ]
        for flag, env, extra, expected in cases:
            with self.subTest(flag=flag, env=env, extra=extra):
                self.assertEqual(_resolve_file_backend_dir(flag, env, extra), expected)


if __name__ == "__main__":
    unittest.main()
