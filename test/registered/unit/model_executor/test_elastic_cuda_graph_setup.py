"""Fork-owned regression case from the file upstream #53964 pruned.

merge-#7 B2 re-home (marker: cuda_graph_setup.py). Only the fork case is
re-planted; upstream's own `test_post_start_budget_refresh_skips_scale_joiner`
was byte-identical to its pre-merge copy and stays pruned with its #53964
authority (B4-audit precedent, entry-314 law). The fork delta this file
carries is the `device="cpu"` anchor on the model_runner stub --
recapture_elastic_cuda_graph reads model_runner.device in
_prewarm_model_cuda_graphs, so the stub must state a device (entry-314-era
elastic re-anchor; dossier
replant/test_registered_unit_model_executor_test_elastic_cuda_graph_setup.py.ours-dropped.txt).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    GraphCapture,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestElasticCudaGraphSetup(unittest.TestCase):
    def test_recapture_repeats_warmup_after_rendezvous(self):
        model_runner = SimpleNamespace(device="cpu", _kernel_warmed_up=True)
        eager_runner = Mock()
        decode_runner = Mock()
        replacement = Mock()
        capture = GraphCapture(
            runner=replacement,
            memory_phase="decode",
            memory_usage_gb=1,
            capture_time=2,
        )

        def capture_decode_graph(*, model_runner):
            self.assertFalse(model_runner._kernel_warmed_up)
            return capture

        with (
            patch.object(graph_setup.current_platform, "synchronize"),
            patch.object(graph_setup.current_platform, "empty_cache"),
            patch.object(graph_setup, "set_global_graph_memory_pool"),
            patch.object(graph_setup.gc, "collect"),
            patch.object(graph_setup, "refresh_deep_gemm_layout_memory_budget"),
            patch.object(
                graph_setup,
                "capture_decode_graph",
                side_effect=capture_decode_graph,
            ),
        ):
            graph_setup.drop_elastic_cuda_graph_state(
                decode_runner=decode_runner,
                eager_runner=eager_runner,
            )
            result = graph_setup.recapture_elastic_cuda_graph(
                model_runner=model_runner,
            )

        decode_runner.backend.cleanup.assert_called_once_with()
        self.assertIs(result, capture)


if __name__ == "__main__":
    unittest.main()
