"""CPU binding regression for the 2026-12-04 9d boot crash in the GDN EXTEND path.

Merge-#7's census re-plant left TWO same-kwarg double-append unions of the class
B2-C6 caught at the ``gdn_triton.extend`` call site -- "kept the other arm's
placement too":

1. ``sglang/kernels/ops/attention/fla/chunk.py`` -- upstream (#44195) carries the
   tracked-prefill feature with ``track_state``/``track_chunk_idx`` at the TAIL of
   ``ChunkGatedDeltaRuleFunction.forward`` and of its ``.apply`` list; the fork
   carried the same pair MIDDLE-placed. The merge re-anchored every signature to
   the fork's middle placement but made the apply() list a UNION of both arms, so
   the positional call overflowed ``forward`` -- the boot's exact failure:
   ``TypeError: ChunkGatedDeltaRuleFunction.forward() takes from 9 to 18
   positional arguments but 20 were given``.

2. ``gdn_triton.target_verify`` -- upstream gates the lossless-verify buffers
   behind a ``**tuple_args`` dict; the fork passed the same three keys explicitly.
   Unpacking both raises "got multiple values for keyword argument
   'u_states_buffer'" on EVERY lossless GDN verify under
   --enable-linear-replayssm-spec (the boot's spec config): the third boot
   waiting behind the EXTEND crash, fixed with it.

The tests drive the REAL call boundary ``TritonGDNKernel.extend`` /
``.target_verify`` (what ``gdn_backend.forward_extend`` calls) with small CPU
tensors. The arity failures raise while ``torch.autograd.Function.apply`` binds
``forward`` -- before any Triton kernel launches -- and the post-fix call
completes with the chunk kernel's building blocks stubbed at the module
boundary, which additionally proves the tracked-state pair reaches
``chunk_gated_delta_rule_fwd_h`` and that the returned 3-tuple ``(o, None, h)``
keeps the shape the backend unpacks.
"""

import ast
import contextlib
import inspect
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import sglang.kernels.ops.attention.fla.chunk as fla_chunk
import sglang.kernels.ops.attention.fla.utils as fla_utils
import sglang.srt.layers.attention.linear.kernels.gdn_triton as gdn_triton_mod
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _boot_shapes(B=2, T_per_seq=64, Hk=4, Hv=8, K=64, V=64):
    """Small CPU stand-ins for the boot's 32 seqs x 128 tokens EXTEND dummy."""
    T = B * T_per_seq
    torch.manual_seed(0)
    return dict(
        q=torch.randn(1, T, Hk, K, dtype=torch.bfloat16),
        k=torch.randn(1, T, Hk, K, dtype=torch.bfloat16),
        v=torch.randn(1, T, Hv, V, dtype=torch.bfloat16),
        g=torch.nn.functional.logsigmoid(torch.randn(1, T, Hv, dtype=torch.bfloat16)),
        beta=torch.sigmoid(torch.randn(1, T, Hv, dtype=torch.bfloat16)),
        ssm_states=torch.randn(B + 2, Hv, V, K, dtype=torch.float32),
        cache_indices=torch.arange(B, dtype=torch.int32),
        query_start_loc=torch.arange(0, T + 1, T_per_seq, dtype=torch.long),
    )


class _ChunkKernelStubs:
    """Stub the Triton building blocks that chunk_gated_delta_rule_fwd launches.

    Everything ABOVE these names stays real code: the public entry validation,
    the positional ``.apply`` bind, ``forward``'s body, and
    ``chunk_gated_delta_rule_fwd``'s keyword hand-offs -- exactly the surfaces
    the boot crashed on.
    """

    def __init__(self):
        self.recorder = {}

    def __enter__(self):
        rec = self.recorder

        def l2norm_fwd(x):
            return x

        def chunk_local_cumsum(g, **kwargs):
            rec["cumsum"] = kwargs
            return g

        def chunk_gated_delta_rule_fwd_intra(**kwargs):
            rec["intra"] = kwargs
            # (w, u, A); the shapes only flow through the remaining stubs.
            return kwargs["k"], kwargs["v"], None

        def chunk_gated_delta_rule_fwd_h(**kwargs):
            rec["fwd_h"] = kwargs
            h = torch.zeros(1, dtype=torch.float32)
            rec["h_out"] = h
            return h, kwargs["u"]

        def chunk_fwd_o(**kwargs):
            rec["chunk_fwd_o"] = kwargs
            return kwargs["out"] if kwargs["out"] is not None else kwargs["v"]

        def prepare_chunk_indices(cu_seqlens, chunk_size):
            return torch.zeros(2, 2, dtype=torch.long)

        self._patches = [
            patch.object(fla_chunk, "l2norm_fwd", l2norm_fwd),
            patch.object(fla_chunk, "chunk_local_cumsum", chunk_local_cumsum),
            patch.object(
                fla_chunk,
                "chunk_gated_delta_rule_fwd_intra",
                chunk_gated_delta_rule_fwd_intra,
            ),
            patch.object(
                fla_chunk, "chunk_gated_delta_rule_fwd_h", chunk_gated_delta_rule_fwd_h
            ),
            patch.object(fla_chunk, "chunk_fwd_o", chunk_fwd_o),
            patch.object(fla_chunk, "prepare_chunk_indices", prepare_chunk_indices),
            # CPU stand-in for the device ctx the CUDA build opens on
            # tensor.device.index (None for CPU tensors, and torch.cpu has no
            # .device attribute). Production CUDA never takes this path.
            patch.object(
                fla_utils, "custom_device_ctx", lambda index: contextlib.nullcontext()
            ),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()
        return False


def _parse_kernel_module():
    return ast.parse(Path(fla_chunk.__file__).read_text(encoding="utf-8"))


def _apply_call_arg_names(tree):
    """The positional arg names of the ChunkGatedDeltaRuleFunction.apply(...) call."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "apply"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ChunkGatedDeltaRuleFunction"
        ):
            assert not node.keywords, "the .apply call must stay positional"
            return [arg.id for arg in node.args]
    raise AssertionError("no ChunkGatedDeltaRuleFunction.apply call found")


def _forward_param_names(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ClassDef)
            and node.name == "ChunkGatedDeltaRuleFunction"
        ):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                    return [a.arg for a in sub.args.args[1:]]  # drop ctx
    raise AssertionError("no ChunkGatedDeltaRuleFunction.forward found")


class TestGDNExtendChunkArity(CustomTestCase):
    # ------------------------------------------------------------------
    # Site 1: chunk_gated_delta_rule -> ChunkGatedDeltaRuleFunction.apply
    # ------------------------------------------------------------------

    def test_extend_binding_returns_backend_three_tuple(self):
        """The booted dummy EXTEND call must bind forward and return the 3-tuple.

        Pre-fix this raises the boot's exact TypeError inside ``.apply``, before
        any kernel launch (hence the CPU reachability). Post-fix the stubbed
        builders run and the call returns ``(core_attn_out, last_recurrent_state,
        h)`` exactly as gdn_backend's forward_extend unpacks it.
        """
        shapes = _boot_shapes()
        kernel = TritonGDNKernel()
        with _ChunkKernelStubs() as stubs:
            result = kernel.extend(**shapes)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3, "gdn_backend:1804 unpacks exactly 3 values")
        core_attn_out, last_recurrent_state, h = result
        self.assertEqual(core_attn_out.shape, shapes["v"].shape)
        self.assertIsNone(
            last_recurrent_state,
            "the final state lands in the pool in place; this slot is None by design",
        )
        self.assertIs(h, stubs.recorder["h_out"], "h feeds _track_mamba_state_extend")
        # The booted dummy sends the None arm (supports_track_state_snapshot=True).
        self.assertIsNone(stubs.recorder["fwd_h"]["track_state"])
        self.assertIsNone(stubs.recorder["fwd_h"]["track_chunk_idx"])
        self.assertIs(
            stubs.recorder["fwd_h"]["initial_state"],
            shapes["ssm_states"],
            "the pool flows in place, not a copy",
        )
        self.assertIs(
            stubs.recorder["fwd_h"]["initial_state_indices"], shapes["cache_indices"]
        )

    def test_extend_track_snapshot_pair_reaches_fwd_h(self):
        """The feature the extra args CARRIED must survive the dedupe.

        B2-C6's tracked GDN prefill: the fp32 track_state buffer and its
        track_chunk_idx hand off by NAME through public fn -> .apply ->
        forward -> chunk_gated_delta_rule_fwd -> chunk_gated_delta_rule_fwd_h.
        """
        shapes = _boot_shapes()
        track_state = torch.zeros(2, 8, 64, 64, dtype=torch.float32)
        track_chunk_idx = torch.ones(2, dtype=torch.int32)
        kernel = TritonGDNKernel()
        with _ChunkKernelStubs() as stubs:
            kernel.extend(
                **shapes, track_state=track_state, track_chunk_idx=track_chunk_idx
            )
        self.assertIs(stubs.recorder["fwd_h"]["track_state"], track_state)
        self.assertIs(stubs.recorder["fwd_h"]["track_chunk_idx"], track_chunk_idx)

    def test_extend_static_graph_tables_and_mapped_output_bind(self):
        """The two remaining forwarding arms: CUDA-graph static tables and the
        MIS mapped output (both pass by keyword through the whole chain)."""
        shapes = _boot_shapes()
        kernel = TritonGDNKernel()
        chunk_offsets = torch.zeros(2, dtype=torch.long)
        out = torch.zeros(1, shapes["v"].shape[1], 8, 64, dtype=torch.bfloat16)
        output_indices = torch.arange(shapes["v"].shape[1], dtype=torch.int32)
        with _ChunkKernelStubs() as stubs:
            kernel.extend(
                **shapes,
                chunk_indices=torch.zeros(2, 2, dtype=torch.long),
                chunk_offsets=chunk_offsets,
                out=out,
                output_indices=output_indices,
            )
        self.assertIs(stubs.recorder["chunk_fwd_o"]["out"], out)
        self.assertIs(stubs.recorder["chunk_fwd_o"]["output_indices"], output_indices)
        self.assertIs(stubs.recorder["fwd_h"]["chunk_offsets"], chunk_offsets)

    def test_apply_positional_list_equals_forward_parameters_structurally(self):
        """Order-agnostic pin: the .apply list must be a duplicate-free image of
        forward's signature (minus ctx). A census union may RE-PLACE the pair but
        must never carry BOTH placements -- that is the class that boot-died."""
        tree = _parse_kernel_module()
        apply_names = _apply_call_arg_names(tree)
        self.assertEqual(
            len(apply_names),
            len(set(apply_names)),
            f"duplicate positional args in the .apply call: {apply_names}",
        )
        self.assertEqual(apply_names, _forward_param_names(tree))

    def test_backend_unpack_contract_rehomed_through_forward_prefill(self):
        """merge-#8 re-pin (entry-338 contract, evolved by upstream's prefill
        refactor and re-homed by B5): dispatcher.extend still returns the
        boot-#3 3-tuple (consumed inside GDNAttnBackend._forward_prefill),
        which now hands forward_extend a 4-tuple (out, last, h, h_track_buf).
        Both halves are pinned, and the old inline shape is pinned ABSENT, so
        a future merge cannot silently re-union the arms or drop the
        snapshot tail without tripping here."""
        backend = Path(gdn_triton_mod.__file__).parent.parent / "gdn_backend.py"
        text = backend.read_text(encoding="utf-8")
        self.assertIn("        result = self.kernel_dispatcher.extend(\n", text)
        self.assertIn("        return (*result, h_track_buf)\n", text)
        self.assertIn(
            "core_attn_out, last_recurrent_state, h, h_track_buf = self._forward_prefill(",
            text,
        )
        self.assertNotIn(
            "core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(",
            text,
            msg=(
                "the inline EXTEND arm (boot-#3 era) must not reappear "
                "alongside the _forward_prefill home -- that shape is the "
                "union-of-call-sites class"
            ),
        )

    # ------------------------------------------------------------------
    # Site 2: TritonGDNKernel.target_verify
    # ------------------------------------------------------------------

    def test_target_verify_lossless_tuple_buffers_bind_once(self):
        """--enable-linear-replayssm-spec makes the u/k/g buffers non-None.

        The explicit fork arm plus upstream's ``**tuple_args`` arm passed the
        same three keys, raising "got multiple values for keyword argument
        'u_states_buffer'" at every lossless verify -- the third boot waiting
        behind the EXTEND crash.
        """
        shapes = _boot_shapes(B=1, T_per_seq=1)
        buffers = dict(
            A_log=torch.zeros(8, dtype=torch.float32),
            dt_bias=torch.zeros(8, dtype=torch.float32),
            q=shapes["q"],
            k=shapes["k"],
            v=shapes["v"],
            a=shapes["beta"],
            b=shapes["beta"],
            ssm_states=shapes["ssm_states"],
            cache_indices=shapes["cache_indices"][:1],
            query_start_loc=shapes["query_start_loc"][:2],
            intermediate_states_buffer=torch.zeros(
                1, 4, 8, 64, 64, dtype=torch.bfloat16
            ),
            intermediate_state_indices=torch.zeros(1, dtype=torch.int32),
            cache_steps=4,
            retrieve_parent_token=None,
            u_states_buffer=torch.zeros(1, 4, 8, 64, dtype=torch.float32),
            k_states_buffer=torch.zeros(1, 4, 8, 64, dtype=torch.float32),
            g_states_buffer=torch.zeros(1, 4, 8, dtype=torch.float32),
        )
        captured = {}

        def fake_recurrent_update(**kwargs):
            captured.update(kwargs)
            return buffers["v"]

        kernel = TritonGDNKernel()
        with patch.object(
            gdn_triton_mod,
            "fused_sigmoid_gating_delta_rule_update",
            fake_recurrent_update,
        ):
            kernel.target_verify(**buffers)
        # Every key must bind the REAL merged callee, and each exactly once.
        inspect.signature(fused_sigmoid_gating_delta_rule_update).bind(**captured)
        self.assertIs(captured["u_states_buffer"], buffers["u_states_buffer"])
        self.assertIs(captured["k_states_buffer"], buffers["k_states_buffer"])
        self.assertIs(captured["g_states_buffer"], buffers["g_states_buffer"])
        self.assertTrue(captured["disable_state_update"])

    def test_target_verify_without_lossless_tuples_binds(self):
        """All-None buffers (replayssm off): upstream's gated dict stays empty
        and the callee's None defaults take over."""
        shapes = _boot_shapes(B=1, T_per_seq=1)
        captured = {}

        def fake_recurrent_update(**kwargs):
            captured.update(kwargs)
            return shapes["v"]

        kernel = TritonGDNKernel()
        with patch.object(
            gdn_triton_mod,
            "fused_sigmoid_gating_delta_rule_update",
            fake_recurrent_update,
        ):
            kernel.target_verify(
                A_log=torch.zeros(8, dtype=torch.float32),
                dt_bias=torch.zeros(8, dtype=torch.float32),
                q=shapes["q"],
                k=shapes["k"],
                v=shapes["v"],
                a=shapes["beta"],
                b=shapes["beta"],
                ssm_states=shapes["ssm_states"],
                cache_indices=shapes["cache_indices"][:1],
                query_start_loc=shapes["query_start_loc"][:2],
                intermediate_states_buffer=torch.zeros(1, dtype=torch.bfloat16),
                intermediate_state_indices=torch.zeros(1, dtype=torch.int32),
                cache_steps=4,
                retrieve_parent_token=None,
            )
        inspect.signature(fused_sigmoid_gating_delta_rule_update).bind(**captured)
        self.assertIsNone(captured.get("u_states_buffer"))

    def test_decode_round_beta_kwarg_binds(self):
        """The __init__-gated round_beta_to_input_dtype arm rides the same callee
        the merged file now names (it was re-homed to kernels in the RFC move)."""
        shapes = _boot_shapes(B=1, T_per_seq=1)
        captured = {}

        def fake_recurrent_update(**kwargs):
            captured.update(kwargs)
            return shapes["v"]

        kernel = TritonGDNKernel(round_beta_to_input_dtype=True)
        with patch.object(
            gdn_triton_mod,
            "fused_sigmoid_gating_delta_rule_update",
            fake_recurrent_update,
        ):
            kernel.decode(
                q=shapes["q"],
                k=shapes["k"],
                v=shapes["v"],
                a=shapes["beta"],
                b=shapes["beta"],
                A_log=torch.zeros(8, dtype=torch.float32),
                dt_bias=torch.zeros(8, dtype=torch.float32),
                ssm_states=shapes["ssm_states"],
                cache_indices=shapes["cache_indices"][:1],
                query_start_loc=shapes["query_start_loc"][:2],
            )
        inspect.signature(fused_sigmoid_gating_delta_rule_update).bind(**captured)
        self.assertTrue(captured["round_beta_to_input_dtype"])


if __name__ == "__main__":
    unittest.main()
