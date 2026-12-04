"""The fork-only pinned-table cases of the merge-#7-pruned ple_table test home.

MERGE-#7 lineage: upstream's window PRUNED this file (the D-MODIFY/DELETE
marker, entry=314, in qwen4_exp_ple_table.py recorded the census); the
shared allocator/prefetcher/trimmer coverage re-homed itself into
test/registered/kernels/ops/embeddings/test_qwen4_ple_offload.py, but the
four pinned-table cases below existed NOWHERE post-merge -- they are the
fork's unique PLE host-storage guarantees (stack entry 80 / PR #40626
"Pin the PLE host table at its exact size", entry 61 file-backed staging,
entry 167 #42400 backing-file reuse) and B5's allocator/cache
reconciliation (C6: upstream's own _alloc_cuda_host_table adopted, the
fork's NUMA-interleave custody + ple_pinned_mapping accessor kept live)
left them unre-homed. The CLOSEOUT wave consumes the marker by landing
them verbatim here, keeping the era pin (CPU seat: passes plus the
HONEST skips of the CUDA-runtime-gated cases -- the merge-#5 record was
ple_table 19P/3S over the full file).
"""

import tempfile
import unittest

import torch
from sglang.srt.models.qwen4_exp_ple_table import (
    allocate_ple_host_table,
    ple_pinned_mapping,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cuda_ci(est_time=9, stage="base-b", runner_config="1-gpu-small")


class TestPleTablePinnedForkCases(CustomTestCase):
    def test_file_backed_table_has_no_pinned_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table((4, 4), torch.bfloat16, "file", d)
            self.assertIsNone(ple_pinned_mapping(table))

    def test_pinned_table_locks_exactly_its_size(self):
        # The caching host allocator would round 2.5 GiB up to 4 GiB.
        if not torch.cuda.is_available():
            self.skipTest("pinned memory needs a CUDA runtime")
        torch.zeros(1, device="cuda")
        shape, dtype = (5 * 2**27, 2), torch.bfloat16  # 2.5 GiB
        before = _process_rss_bytes()
        table = allocate_ple_host_table(shape, dtype, "pinned", None)
        grown = _process_rss_bytes() - before
        self.assertEqual(tuple(table.shape), shape)
        self.assertEqual(table.dtype, dtype)
        self.assertTrue(table.is_pinned())
        self.assertLess(grown, 3 * 2**30)
        self.assertGreater(grown, 2 * 2**30)

    def test_triton_gather_reads_pinned_table(self):
        # The production gather kernel dereferences the host pointer directly.
        if not torch.cuda.is_available():
            self.skipTest("pinned memory needs a CUDA runtime")
        import triton
        from sglang.srt.models.qwen4_exp import (
            _gather_ple_embedding_from_pinned_kernel,
        )

        rows, dim = 4096, 160
        table = allocate_ple_host_table((rows, dim), torch.bfloat16, "pinned", None)
        table.copy_(torch.randn(rows, dim).to(torch.bfloat16))
        ids = torch.randint(0, rows, (2048,), device="cuda")
        out = torch.empty(2048, dim, dtype=torch.bfloat16, device="cuda")
        _gather_ple_embedding_from_pinned_kernel[(ids.numel(),)](
            table.data_ptr(),
            ids,
            out,
            embedding_dim=dim,
            tp_vocab_start=0,
            tp_vocab_end=rows,
            is_fp8=False,
            BLOCK_D=triton.next_power_of_2(dim),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, table[ids.cpu()].to("cuda")))


def _process_rss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS not found")


if __name__ == "__main__":
    unittest.main()
