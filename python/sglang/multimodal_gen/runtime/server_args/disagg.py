# SPDX-License-Identifier: Apache-2.0
"""Disaggregated diffusion server argument helpers."""

from __future__ import annotations

import copy
from dataclasses import fields
from typing import ClassVar

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
from sglang.multimodal_gen.runtime.utils.common import (
    format_tcp_endpoint,
    parse_tcp_host_port,
)


class DisaggServerArgsMixin:
    DISAGG_RESULT_PORT_OFFSETS: ClassVar[dict[RoleType, int]] = {
        RoleType.ENCODER: 1,
        RoleType.DENOISER: 2,
        RoleType.DECODER: 3,
        RoleType.PROMPT_ENCODER: 4,
        RoleType.IMAGE_ENCODER: 5,
    }

    def for_stage_role(self, role: str, **overrides):
        """resolve each worker independently, without copying auto-tuned parent defaults"""
        values = vars(self)
        if "model_path" in overrides:
            # a different checkpoint owns its config; inherit only transport settings
            kwargs = {k: v for k, v in values.items() if k.startswith("disagg_")}
        else:
            kwargs = {k: values[k] for k in self._explicit_arg_names if k in values}
            kwargs.update(
                model_path=self.model_path, pipeline_config=self.pipeline_config
            )
        kwargs.update(overrides)
        kwargs = copy.deepcopy(kwargs)
        kwargs.update(
            stage_deployment=self.stage_deployment,
            stage_role=role,
            stage_node=None,
            warmup_mode="off",
        )
        return type(self).from_kwargs(**kwargs)

    def get_role_parallelism(self, role_type: RoleType) -> dict[str, int | None]:
        _none = {
            "tp_size": None,
            "sp_degree": None,
            "ulysses_degree": None,
            "ring_degree": None,
        }
        if role_type.is_input_encoder or role_type == RoleType.IMAGE_ENCODER:
            return {**_none, "tp_size": self.encoder_tp}
        if role_type == RoleType.DENOISER:
            return {
                "tp_size": self.denoiser_tp,
                "sp_degree": self.denoiser_sp,
                "ulysses_degree": self.denoiser_ulysses,
                "ring_degree": self.denoiser_ring,
            }
        if role_type == RoleType.DECODER:
            return {**_none, "sp_degree": self.decoder_sp}
        return _none

    def for_disagg_role(self, role_type: RoleType, **overrides):
        """Derive a worker's arguments without inheriting resolved parent topology."""
        values = vars(self)
        kwargs = {
            f.name: values[f.name]
            for f in fields(self)
            if f.init and f.name != "pipeline_config"
        }
        explicit = self._explicit_arg_names.copy()
        # re-run automatic choices for this role's device count, not the parent's
        for name in (
            "tp_size",
            "sp_degree",
            "ulysses_degree",
            "ring_degree",
            "kv_gather_degree",
            "enable_cfg_parallel",
            "cfg_parallel_degree",
            "hsdp_shard_dim",
        ):
            if name not in explicit:
                kwargs.pop(name)
        kwargs["sp_split_auto"] = False
        # role-specific flags override explicit generic flags; validation stays shared
        for name, value in self.get_role_parallelism(role_type).items():
            if value is not None:
                kwargs[name] = value
                explicit.add(name)
        kwargs.update(overrides)
        kwargs.update(
            disagg_role=role_type, disagg_mode=True, _explicit_arg_names=explicit
        )
        return type(self).from_kwargs(**kwargs)

    def derive_pool_result_endpoint(self) -> str:
        host, base_port = parse_tcp_host_port(
            self.disagg_server_addr, "disagg_server_addr"
        )
        role = (
            self.disagg_role
            if isinstance(self.disagg_role, RoleType)
            else RoleType.from_string(self.disagg_role)
        )
        try:
            offset = self.DISAGG_RESULT_PORT_OFFSETS[role]
        except KeyError as exc:
            raise ValueError(
                f"pool result endpoints are only defined for worker roles, got {role.value!r}"
            ) from exc
        return format_tcp_endpoint(host, base_port + offset, "pool_result_endpoint")

    def dag_result_endpoint(self, node_index: int) -> str:
        """Result endpoint for the ``node_index``-th node of a custom DAG.

        Mirrors ``DISAGG_RESULT_PORT_OFFSETS`` for classic roles: node ``i``
        gets ``base_port + i + 1``, leaving the base port for the frontend.

        Workers learn the base address from ``--disagg-server-addr``; the head
        node is that address, so it falls back to its own host and scheduler
        port and both sides derive the same endpoints.

        MERGE-7 B1 re-plant (stack entry 310-B1): merge-#6's take-upstream of
        this file dropped the method while the callers in
        ``pipelines_core/composed_pipeline_base.py`` and
        ``disaggregation/scheduler_mixin.py`` survived -- every real-ServerArgs
        pipeline build was an AttributeError from the merge-#6 tip on. Restored
        verbatim from ea475b84e1.
        """
        if self.disagg_server_addr:
            host, base_port = parse_tcp_host_port(
                self.disagg_server_addr, "disagg_server_addr"
            )
        else:
            host = self.host or "127.0.0.1"
            base_port = self.scheduler_port
        return format_tcp_endpoint(
            host, base_port + node_index + 1, "dag_result_endpoint"
        )

    def resolve_execution_plan(self):
        """Compile ``--disagg-dag`` into an ``ExecutionPlan``, or None.

        Returns None for classic three-role deployments, which the runtime
        treats as an implicit linear DAG.  The compiled plan is cached because
        both the scheduler and the pipeline builder ask for it.
        """
        from sglang.multimodal_gen.runtime.disaggregation.dag import (
            DagSpec,
            ExecutionPlan,
        )

        if not getattr(self, "disagg_dag", None):
            return None

        cached = getattr(self, "_execution_plan", None)
        if cached is not None:
            return cached

        spec = DagSpec.load(self.disagg_dag)
        for index, role in enumerate(spec.roles):
            pool = spec.get_pool(role.name)
            if pool is not None and not pool.result_endpoint:
                pool.result_endpoint = self.dag_result_endpoint(index)

        plan = ExecutionPlan.compile(spec)
        self._execution_plan = plan
        return plan

    def derive_pool_work_endpoint(self) -> str:
        from sglang.srt.utils.network import NetworkAddress

        return NetworkAddress(self.disagg_p2p_hostname, self.scheduler_port).to_tcp()

    @classmethod
    def add_disagg_cli_args(cls, parser: FlexibleArgumentParser) -> None:
        parser.add_argument(
            "--stage-node",
            type=str,
            default=None,
            help="Launch every stage worker assigned to this node in --stage-deployment.",
        )
        parser.add_argument(
            "--stage-deployment",
            type=str,
            default=None,
            help="JSON stage contracts and role placement; omit --stage-role to launch the coordinator.",
        )
        parser.add_argument(
            "--stage-role",
            type=str,
            default=None,
            help="Named stage group to execute from --stage-deployment.",
        )
        parser.add_argument(
            "--stage-endpoint",
            type=str,
            default=None,
            help="This stage worker's private TCP endpoint, as listed in the deployment.",
        )
        role_default = (
            cls.disagg_role.value
            if isinstance(cls.disagg_role, RoleType)
            else cls.disagg_role
        )
        parser.add_argument(
            "--disagg-role",
            type=str,
            default=role_default,
            choices=RoleType.choices(),
            help="Role for disaggregated pipeline.",
        )
        parser.add_argument(
            "--disagg-timeout",
            type=int,
            default=cls.disagg_timeout,
            help="Timeout in seconds for pending disagg requests. "
            f"Default: {cls.disagg_timeout}.",
        )
        parser.add_argument(
            "--disagg-max-slots-per-instance",
            type=int,
            default=cls.disagg_max_slots_per_instance,
            help="Retained results per stage worker and coordinator request capacity.",
        )
        parser.add_argument(
            "--disagg-dispatch-policy",
            type=str,
            default=cls.disagg_dispatch_policy,
            choices=["round_robin", "max_free_slots"],
            help="Dispatch policy for pool mode disagg routing.",
        )
        parser.add_argument(
            "--disagg-transfer-pool-size",
            type=int,
            default=cls.disagg_transfer_pool_size,
            help="Size of the P2P transfer buffer pool in bytes.",
        )
        parser.add_argument(
            "--disagg-p2p-hostname",
            type=str,
            default=cls.disagg_p2p_hostname,
            help="Local IP or hostname for the P2P engine and standalone worker listener (default: loopback).",
        )
        parser.add_argument(
            "--disagg-ib-device",
            type=str,
            default=cls.disagg_ib_device,
            help="InfiniBand device for P2P RDMA transfers.",
        )
        parser.add_argument(
            "--disagg-server-addr",
            type=str,
            default=cls.disagg_server_addr,
            help="DiffusionServer head node address for per-role launch mode.",
        )
        parser.add_argument(
            "--encoder-urls",
            type=str,
            default=cls.encoder_urls,
            help="Encoder instance work endpoints for DiffusionServer head mode.",
        )
        parser.add_argument(
            "--prompt-encoder-urls",
            type=str,
            default=cls.prompt_encoder_urls,
            help="Semicolon-separated prompt encoder endpoints; use with --image-encoder-urls instead of --encoder-urls.",
        )
        parser.add_argument(
            "--image-encoder-urls",
            type=str,
            default=cls.image_encoder_urls,
            help="Semicolon-separated image encoder endpoints for split encoding.",
        )
        parser.add_argument(
            "--denoiser-urls",
            type=str,
            default=cls.denoiser_urls,
            help="Denoiser instance work endpoints for DiffusionServer head mode.",
        )
        parser.add_argument(
            "--decoder-urls",
            type=str,
            default=cls.decoder_urls,
            help="Decoder instance work endpoints for DiffusionServer head mode.",
        )
        parser.add_argument(
            "--encoder-tp",
            type=int,
            default=cls.encoder_tp,
            help="Tensor parallelism for encoder role.",
        )
        parser.add_argument(
            "--denoiser-tp",
            type=int,
            default=cls.denoiser_tp,
            help="Tensor parallelism for denoiser role.",
        )
        parser.add_argument(
            "--denoiser-sp",
            type=int,
            default=cls.denoiser_sp,
            help="Sequence parallelism for denoiser role.",
        )
        parser.add_argument(
            "--denoiser-ulysses",
            type=int,
            default=cls.denoiser_ulysses,
            help="Ulysses SP degree for denoiser role.",
        )
        parser.add_argument(
            "--denoiser-ring",
            type=int,
            default=cls.denoiser_ring,
            help="Ring SP degree for denoiser role.",
        )
        parser.add_argument(
            "--decoder-sp",
            type=int,
            default=cls.decoder_sp,
            help="Sequence parallelism for decoder role.",
        )


# S-MERGE5-DIFFUSION-RESIDUE (B6 @ merge-#8): entry-139 marker RETIRED. The
# fork's pool-work-endpoint advertisement (format_tcp_endpoint("0.0.0.0", ...))
# was superseded NATIVELY upstream: f044fe7574 disagg.py derives the same
# endpoint through NetworkAddress(self.disagg_p2p_hostname, ...), and the
# scheduler side refuses non-concrete hosts fail-loud. No fork loss.
