"""Ported ring-accessory gate for the Mori QSA_PENDING item-length check (#54413).

WHAT: the conn-side fail-before-overwrite gate in
``MoriKVManager._send_swa_dsa_state`` rejects prefill/decode peers whose
``QSA_PENDING`` item lengths disagree, so a mixed-width pending-ring layout
can never let one entry's offsets write through another peer's bytes.

PORT PROVENANCE: this is accessory (a) of /tmp/opencode/ring-audit-2026-12-03/
RING-DECISION.md section 3 item 1 -- the conn.py hunk as finalized by upstream
5723dbac4f7ab045e54f3ff7650527c1b9582fe1 (QSA_PENDING-only form of the block
introduced by 750dabddc6177bc496dc66403000bff4afe08368). The QSA-ring SIZING
commits of #54413 (3b39db0bf7 core, 5723dbac4f as a whole) are REJECTED per
that audit: entry-285/287 stay, and no ``qsa_ring_size`` attribute enters this
tree. The retraction test 750dabddc6 shipped alongside (deleted again by
5723dbac4f) and the common.py hunk (series-final net = zero) are NOT ported.

HOSTING NOTE (why this is a NEW file): upstream grew this case inside
test/registered/unit/disaggregation/test_disaggregation_wire.py, which is a
B2-wave fenced re-home target at this tip; per the wave-1 brief the case lives
here instead, and it is self-contained (stub pool, no wire-file helpers).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.qsa_kv_pool import QSA_ROPE_STATE_LAYER_ID


class TestMoriQsaPendingGate(unittest.TestCase):
    def test_mori_qsa_ring_transfer_preserves_request_rows(self):
        from sglang.test.mori_stub import mori_stub

        stub = mori_stub()
        if stub is not None:
            stub.start()
            self.addCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        for src_rows, dst_rows in ((4, 4), (8, 8), (12, 12), (4, 8), (8, 4)):
            with self.subTest(src_rows=src_rows, dst_rows=dst_rows):
                src_lens = [src_rows * 2, src_rows * 24]
                dst_lens = [dst_rows * 2, dst_rows * 24]
                sources = [
                    bytearray((i % 251 for i in range(6 * n))) for n in src_lens
                ]
                destinations = [bytearray([255] * (6 * n)) for n in dst_lens]
                expected = [bytearray(x) for x in destinations]
                manager = object.__new__(MoriKVManager)
                manager.pp_size = manager.state_tp_size = 1
                manager._peers = {"decode": SimpleNamespace(remote=None)}

                def write(*, remote, src, dst, plan):
                    for begin, end, count in plan.tolist():
                        memoryview(destinations[dst])[
                            end : end + count
                        ] = sources[src][begin : begin + count]
                    return []

                manager._submit_batch_transfer_plan = write
                kwargs = dict(
                    peer_info=SimpleNamespace(decode_tp_size=1, engine_key="decode"),
                    src_state_indices=np.array([2], dtype=np.int32),
                    dst_state_indices=np.array([3], dtype=np.int32),
                    src_keys=[0, 1],
                    dst_keys=[0, 1],
                    src_state_item_lens=src_lens,
                    dst_state_item_lens=dst_lens,
                    state_type=StateType.QSA_PENDING,
                    src_layer_ids=[24, QSA_ROPE_STATE_LAYER_ID],
                    dst_layer_ids=[24, QSA_ROPE_STATE_LAYER_ID],
                )
                if src_rows != dst_rows:
                    with self.assertRaisesRegex(
                        RuntimeError, "QSA_PENDING layout differs"
                    ):
                        manager._send_swa_dsa_state(**kwargs)
                else:
                    manager._send_swa_dsa_state(**kwargs)
                    for i, n in enumerate(src_lens):
                        expected[i][3 * n : 4 * n] = sources[i][2 * n : 3 * n]
                self.assertEqual(destinations, expected)


if __name__ == "__main__":
    unittest.main()
