# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, validation, and lifecycle tests for Mistral 5 SM120 rooftop paths.

Covers:
- Functional ``PreparedDSAIndexer`` page-table selection and baked-``ROWS`` gate bounds checks.
- ``--dcp-size {2,4}`` parameter planning, Nit #1 ``page_tokens`` alignment, and multi-host
  subgroup DCP routing (intra-host PCIe vs cross-host subgroup RoCE vs full-world RoCE).
- Unified ``supports_dcp_prefill_recon`` predicate preventing BF16-KV (``fp8_kv_cache=False``)
  prefill crashes between ``bootstrap``, ``PreparedMistral5Decoder``, and ``PreparedSparseMQA``.
- Speculative teardown registering ``spec_ctx.mtp`` in both ``_RankCleanup.decoders`` and
  ``_collect_close_resources`` so ``_MTPLane._routed_task`` closures are deregistered from
  ``side_streams._TASKS``.
- Persistent megakernel SM portability (``min_compute_sms``, ``cooperative_grid_policy is None``,
  reduced-SM ``inspect_*`` fallback) and ``ScratchArena`` ``reserve_sms`` / ``register_parallel``
  contracts on ``PreparedMistral5RoutedLocal``, ``PreparedMistral5CompactPrefillExperts``, and
  ``_MTPCollectives.dim_all_reduce_plan``.
- ``--moe-w2-compact`` VRAM ledger invariance with/without ``--expert-scale-compression csf``
  and SM120/SM121, offload, ``PreparationConfig``, and ``Mistral5Weights.load`` validation guards.
- Disjoint vs in-place noalias dispatch in ``merge_owned_topk`` and partial-overlap rejection.
- Rebase hygiene confirming no duplicate ``expert_scale_compression`` definitions in ``bootstrap``.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from hyperflare_recipes.recipes.mistral5 import attention as m5_attn
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_boot
from hyperflare_recipes.recipes.mistral5 import dcp as m5_dcp
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import persistent_finish as m5_finish
from hyperflare_recipes.recipes.mistral5 import persistent_gdp as m5_gdp
from hyperflare_recipes.recipes.mistral5 import persistent_routed as m5_routed
from hyperflare_recipes.recipes.mistral5 import recipe as m5_recipe
from hyperflare_recipes.recipes.mistral5.config import DSAConfig, FusedBlockSpec, GDPConfig
from hyperflare_recipes.recipes.mistral5.dcp import (
    ContextParallel,
    ContextShards,
    supports_dcp_prefill_recon,
)
from hyperflare_recipes.recipes.mistral5.mtp import PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    Mistral5Parameters,
    _Mistral5ContextParallelParameters,
)
from b12x.decode import Mistral5CompactMoEWeights
from hyperflare_recipes.recipes.mistral5.weights import (
    DSAIndexerWeights,
    Mistral5Weights,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation.scratch import ScratchArena


def _checkpoint(alias: str):
    for ckpt in RECIPE.checkpoints:
        if ckpt.alias == alias:
            return ckpt
    raise AssertionError(f"checkpoint {alias!r} not found")


def _gpu(capability: tuple[int, int] = (12, 0), memory_bytes: int = 96 << 30):
    return SimpleNamespace(capability=capability, memory_bytes=memory_bytes)


def _dummy_dsa_indexer_parts(tokens: int = 16, hidden: int = 128, topk: int = 512):
    dsa_cfg = DSAConfig(
        topk=topk,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    weights = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((hidden,), dtype=torch.bfloat16),
        q_input_norm_bias=torch.zeros((hidden,), dtype=torch.bfloat16),
        wq_b=torch.zeros((dsa_cfg.n_heads * dsa_cfg.head_dim, hidden), dtype=torch.bfloat16),
        wk_weights_proj=torch.zeros((dsa_cfg.head_dim + dsa_cfg.n_heads, hidden), dtype=torch.bfloat16),
        k_norm_weight=torch.ones((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        k_norm_bias=torch.zeros((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        head_dim=dsa_cfg.head_dim,
        n_heads=dsa_cfg.n_heads,
    )
    index_k_cache = torch.zeros((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    return dsa_cfg, weights, index_k_cache, source


# ---------------------------------------------------------------------------
# Blocker #1 & Should-Fix #2: Functional PreparedDSAIndexer page-table & rows
# ---------------------------------------------------------------------------


def test_functional_dsa_indexer_uses_replacement_token_page_table_and_honors_custom_select_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Functional PreparedDSAIndexer scores replacement meta.token_page_table unless custom select_page_table was bound."""
    seen_tables: list[torch.Tensor] = []

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(self, q, w, cache, page_table, lengths, active_width, output, *, caps, **kwargs):
            self._topk = int(caps.topk)
            self._functional = False
            self.init_page_table = page_table

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, q=None, w=None, page_table=None, lengths=None, active_width=None, **kwargs):
            seen_tables.append(page_table)
            return torch.zeros((q.shape[0], self._topk), dtype=torch.int32, device=q.device)

    monkeypatch.setattr(m5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(m5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(m5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_attn, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(m5_attn, "supports_fp8_request_ids", lambda *a, **kw: True)

    tokens = 32
    dsa_cfg, weights, index_k_cache, source = _dummy_dsa_indexer_parts(tokens=tokens)
    scratch = m5_attn.DSAIndexerScratch.allocate(tokens, 128, dsa_cfg, "cpu", context_world=1)
    meta_init = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 16, "cpu", shared_page_table=False)
    meta_runtime = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 16, "cpu", shared_page_table=False)
    meta_runtime.token_page_table.fill_(7)

    # 1. Default (no custom select_page_table): functional call must score meta_runtime.token_page_table.
    op_default = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.default",
        workspace=None,
    )
    op_default.functional(session=SimpleNamespace())
    op_default(source, metadata=meta_runtime)
    assert len(seen_tables) == 1
    assert seen_tables[0] is meta_runtime.token_page_table
    assert seen_tables[0] is not meta_init.token_page_table

    # 2. Custom select_page_table (e.g. DCP recon identity table): stays pinned and disables grouped request_ids.
    custom_pt = torch.arange(16, dtype=torch.int32).view(1, 16)
    op_custom = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.custom",
        workspace=None,
        select_page_table=custom_pt,
    )
    assert op_custom._has_custom_select_page_table is True
    assert op_custom._use_grouped_request_ids is False
    assert op_custom.selection.init_page_table is custom_pt
    op_custom.functional(session=SimpleNamespace())
    op_custom(source, metadata=meta_runtime)
    assert len(seen_tables) == 2
    assert seen_tables[1] is custom_pt


def test_dsa_indexer_rejects_mismatched_positions_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedDSAIndexer fails closed when replacement metadata.positions length disagrees with self.tokens."""

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(self, *a, caps, **kw):
            self._topk = int(caps.topk)

        def functional(self, *, session):
            return self

        def __call__(self, *a, **kw):
            return torch.zeros((16, self._topk), dtype=torch.int32)

    monkeypatch.setattr(m5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(m5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(m5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_attn, "launch_triton", lambda *a, **kw: None)

    tokens = 16
    dsa_cfg, weights, index_k_cache, source = _dummy_dsa_indexer_parts(tokens=tokens)
    scratch = m5_attn.DSAIndexerScratch.allocate(tokens, 128, dsa_cfg, "cpu", context_world=1)
    meta_init = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 8, "cpu", shared_page_table=False)
    op = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.bounds",
        workspace=None,
    )
    bad_meta = m5_attn.SparseMQAMetadata.allocate(tokens - 4, 4, 8, "cpu", shared_page_table=False)

    with pytest.raises(ValueError, match=r"metadata\.positions has 12 rows, expected 16"):
        op.run_local_scores(source, metadata=bad_meta)
    op.functional(session=SimpleNamespace())
    with pytest.raises(ValueError, match=r"metadata\.positions has 12 rows, expected 16"):
        op(source, metadata=bad_meta)


# ---------------------------------------------------------------------------
# Blocker #2 & Nit #1: --dcp-size planning and multi-host subgroup DCP
# ---------------------------------------------------------------------------


def test_dcp_size_cli_defaults_validation_and_flash_tp8_page_tokens() -> None:
    """Validate --dcp-size defaults, invalid combinations, and TP8 default page_tokens alignment."""
    flash = _checkpoint("nemochonk-flash")
    params_default = Mistral5Parameters()
    assert params_default.context_parallel.effective_size(1) == 1
    assert params_default.context_parallel.effective_size(2) == 2
    assert params_default.context_parallel.effective_size(4) == 4
    assert params_default.context_parallel.effective_size(8) == 4

    # Nit #1: direct recipe.costs(8, ...) matches default DCP=4 (64 * 4 = 256).
    costs_tp8 = RECIPE.costs(8, params_default.speculation, flash)
    assert costs_tp8.page_tokens == 64 * 4

    # Valid --dcp-size 2 on TP4 and TP8.
    p_dcp2 = replace(params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=2))
    ctx_tp4 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_dcp2, gpus=(_gpu(),) * 4)
    p_dcp2.validate(ctx_tp4)
    assert p_dcp2.context_parallel.adjust_page_tokens(64, ctx_tp4) == 128
    assert p_dcp2.context_parallel.reproduction_args(ctx_tp4) == ["--dcp-size", "2"]

    # Reject --dcp-size on TP1, non-divisor, unsupported size, and --no-context-parallel.
    ctx_tp1 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=1, root=p_dcp2, gpus=(_gpu(),))
    with pytest.raises(UsageError, match="divide|requires tensor-parallel world size > 1"):
        p_dcp2.validate(ctx_tp1)

    p_dcp4 = replace(params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=4))
    ctx_tp2 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=2, root=p_dcp4, gpus=(_gpu(),) * 2)
    with pytest.raises(UsageError, match="divide"):
        p_dcp4.validate(ctx_tp2)

    p_disabled_with_size = replace(
        params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=False, size=2)
    )
    ctx_disabled = ParameterContext(
        recipe=RECIPE, checkpoint=flash, world_size=4, root=p_disabled_with_size, gpus=(_gpu(),) * 4
    )
    with pytest.raises(UsageError, match="cannot be combined with --no-context-parallel"):
        p_disabled_with_size.validate(ctx_disabled)


def test_build_dcp_context_multi_host_subgroup_and_intra_host_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_build_dcp_context routes intra-host subgroups to local PCIe and cross-host subgroups to subgroup RoCE."""
    import torch.distributed as dist
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct, pcie_sm_allgather

    model_cfg = SimpleNamespace(n_heads=32, head_dim=256, dsa=SimpleNamespace(topk=2048))

    def _run_case(*, world_size: int, rank: int, dcp_size: int | None, hosts: list[str]):
        roce_calls: list[dict] = []
        pcie_calls: list[str] = []
        registered_groups: list[tuple[tuple[int, ...], object]] = []
        new_groups: list[tuple[int, ...]] = []

        class _FakePG:
            def __init__(self, ranks: tuple[int, ...]):
                self.ranks = ranks

        monkeypatch.setattr(dist, "get_backend", lambda _g: "gloo")
        monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g: list(range(world_size)))

        def _fake_new_group(ranks, backend=None):
            t = tuple(ranks)
            new_groups.append(t)
            return _FakePG(t)

        monkeypatch.setattr(dist, "new_group", _fake_new_group)
        monkeypatch.setattr(
            m5_boot,
            "create_roce_runtime",
            lambda group, device, **kw: (
                roce_calls.append({"ranks": group.ranks, "gather_bytes": kw["gather_bytes"]})
                or SimpleNamespace(kind="sub_roce", world_size=len(group.ranks), ranks=group.ranks, close=lambda: None)
            ),
        )
        monkeypatch.setattr(
            m5_boot,
            "create_head_exchange",
            lambda group, device, **kw: (
                pcie_calls.append("heads")
                or SimpleNamespace(kind="pcie_heads", world_size=len(group.ranks), close=lambda: None)
            ),
        )
        monkeypatch.setattr(
            pcie_sm_allgather.PCIeSmP2PAllGather,
            "from_exchange_group",
            classmethod(
                lambda cls, **kw: (
                    pcie_calls.append("cands")
                    or SimpleNamespace(kind="pcie_cands", close=lambda: None)
                )
            ),
        )
        monkeypatch.setattr(
            pcie_dcp_kv_reconstruct.PCIeDCPKVReconstruct,
            "from_exchange_group",
            classmethod(
                lambda cls, **kw: (
                    pcie_calls.append("recon")
                    or SimpleNamespace(kind="pcie_recon", close=lambda: None)
                )
            ),
        )
        monkeypatch.setattr(
            m5_boot.Mistral5DCPReconBuffer,
            "allocate",
            classmethod(lambda cls, **kw: SimpleNamespace(max_superpages=kw["max_superpages"])),
        )
        monkeypatch.setattr(
            "ignition.preparation.persistent.persistent_copy",
            lambda tensor: tensor,
        )

        params = replace(
            m5_boot._default_parameters(),
            context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=dcp_size),
        )
        cfg = m5_boot.PreparationConfig(devices=tuple(range(world_size)), parameters=params)
        coordinator = SimpleNamespace(
            hosts=hosts,
            spans_hosts=len(set(hosts)) > 1,
            register_group=lambda ranks, pg: registered_groups.append((ranks, pg)),
        )
        ipc = SimpleNamespace(for_group=lambda pg: SimpleNamespace(group=pg))
        full_collective = SimpleNamespace(kind="full_roce", world_size=world_size)
        cleanup = m5_boot._RankCleanup(torch.device("cpu"))

        ctx, pg_closer = m5_boot._build_dcp_context(
            config=cfg,
            model_cfg=model_cfg,
            shard=TensorParallelShard(rank, world_size),
            group=_FakePG(tuple(range(world_size))),
            device=torch.device("cpu"),
            coordinator=coordinator,
            ipc=ipc,
            collective=full_collective,
            core_storage=None,
            exchange_rows=256,
            blocks=4,
            cleanup=cleanup,
        )
        return ctx, pg_closer, roce_calls, pcie_calls, registered_groups, cleanup, full_collective

    # Case A: 2x4G TP8 default DCP=4 -> each 4-GPU subgroup is intra-host -> local PCIe DCP!
    ctx_a, closer_a, roce_a, pcie_a, regs_a, cleanup_a, _ = _run_case(
        world_size=8, rank=5, dcp_size=None, hosts=["h0"] * 4 + ["h1"] * 4
    )
    assert ctx_a is not None and ctx_a.remote is False
    assert ctx_a.shards.world == 4 and ctx_a.shards.rank == 1
    assert roce_a == []
    assert pcie_a == ["heads", "cands", "recon"]
    assert regs_a[0][0] == (4, 5, 6, 7)
    assert closer_a in cleanup_a.process_groups
    assert len(cleanup_a.collectives) == 3

    # Case B: 4x2G TP8 default DCP=4 -> subgroup {0,1,2,3} spans 2 hosts -> dedicated 4-rank RoCE runtime!
    ctx_b, closer_b, roce_b, pcie_b, regs_b, cleanup_b, full_b = _run_case(
        world_size=8, rank=2, dcp_size=None, hosts=["h0", "h0", "h1", "h1", "h2", "h2", "h3", "h3"]
    )
    assert ctx_b is not None and ctx_b.remote is True
    assert ctx_b.shards.world == 4 and ctx_b.shards.rank == 2
    assert ctx_b.heads is not full_b and ctx_b.candidates is ctx_b.heads
    assert ctx_b.heads.world_size == 4
    assert len(roce_b) == 1 and roce_b[0]["ranks"] == (0, 1, 2, 3)
    assert pcie_b == []
    assert ctx_b.heads in cleanup_b.collectives
    assert closer_b in cleanup_b.process_groups

    # Case C: 4x1G TP4 --dcp-size 2 -> subgroup {2,3} spans 2 hosts -> dedicated 2-rank RoCE runtime!
    ctx_c, _, roce_c, pcie_c, _, cleanup_c, full_c = _run_case(
        world_size=4, rank=3, dcp_size=2, hosts=["h0", "h1", "h2", "h3"]
    )
    assert ctx_c is not None and ctx_c.remote is True
    assert ctx_c.shards.world == 2 and ctx_c.shards.rank == 1
    assert ctx_c.heads is not full_c and ctx_c.heads.world_size == 2
    assert len(roce_c) == 1 and roce_c[0]["ranks"] == (2, 3)
    assert pcie_c == []
    assert ctx_c.heads in cleanup_c.collectives

    # Case D: 4x1G TP4 full-world DCP=4 -> reuses full-world RoCE collective directly!
    ctx_d, closer_d, roce_d, pcie_d, _, cleanup_d, full_d = _run_case(
        world_size=4, rank=1, dcp_size=None, hosts=["h0", "h1", "h2", "h3"]
    )
    assert ctx_d is not None and ctx_d.remote is True
    assert ctx_d.heads is full_d and ctx_d.candidates is full_d
    assert roce_d == [] and pcie_d == [] and closer_d is None
    assert cleanup_d.collectives == []


# ---------------------------------------------------------------------------
# Blocker #3: Single-host DCP prefill recon vs BF16 KV (fp8_kv_cache=False)
# ---------------------------------------------------------------------------


def test_dcp_prefill_recon_predicate_requires_fp8_kv_cache() -> None:
    """Shared supports_dcp_prefill_recon requires fp8_kv_cache=True across all callers."""
    shards = ContextShards.on(0, 2, torch.device("cpu"))
    local_ctx = ContextParallel(
        shards=shards,
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=False,
        recon=object(),
        recon_buffer=object(),
        identity_page_table=torch.zeros((1, 4), dtype=torch.int32),
    )
    remote_ctx = ContextParallel(
        shards=shards,
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=True,
    )
    assert local_ctx.supports_prefill_recon is True
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is True
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=False, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="decode", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=False, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=False
    ) is False
    assert supports_dcp_prefill_recon(
        remote_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        None, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False


def test_decoder_and_sparse_mqa_agree_on_bf16_kv_dcp_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    """When fp8_kv_cache=False, PreparedMistral5Decoder disables recon and allocates DCP scratch."""
    tokens, dim = 4, 128
    seen_mqa: list[dict] = []

    def _fake_mqa(*args, **kwargs):
        scratch_arg = args[3]
        seen_mqa.append({
            "context": kwargs.get("context"),
            "has_dcp_scores": scratch_arg.indexer is not None and scratch_arg.indexer.selected_scores is not None,
        })
        return SimpleNamespace(all_reduce=None, collective_plans=lambda: ())

    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedSparseMQA", _fake_mqa)
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_mxfp8_inputs", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_tiered_moe", lambda *a, **kw: False)

    spec = FusedBlockSpec(
        block_idx=0,
        mixer_sublayer_idx=0,
        ffn_sublayer_idx=None,
        ffn_weight_layer_idx=None,
        mixer_type="sparse_mqa",
        ffn_type="none",
        use_sparse=True,
        has_indexer=True,
        has_shortcut_moe=False,
    )
    dsa_cfg = DSAConfig(
        topk=512,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=False,
    )
    cfg = SimpleNamespace(
        dim=dim,
        head_dim=64,
        hidden_dim=128,
        n_heads=4,
        n_kv_heads=1,
        vocab_size=256,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="silu",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=3,
        ),
        dsa=dsa_cfg,
        moe=SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            expert_latent_dim=32,
            shared_intermediate_dim=128,
            routed_scale=1.0,
            renorm_strategy="NORMALIZED_SIGMOID",
            router_bias_space="score",
            expert_latent_rms_norm=True,
        ),
        blocks=(spec,),
    )
    z3 = torch.zeros((3,), dtype=torch.float32)
    zn = torch.ones((dim,), dtype=torch.bfloat16)
    conn = SimpleNamespace(read_logit=z3, write_logit=z3, retention_logit=z3)
    block = SimpleNamespace(
        spec=spec,
        mixer=SimpleNamespace(
            qkv_proj=torch.zeros((1, 1), dtype=torch.bfloat16),
            indexer=SimpleNamespace(wq_b=torch.zeros((1, 1), dtype=torch.bfloat16)),
        ),
        attention_connection=conn,
        attention_norm=zn,
        ffn=None,
        ffn_connection=None,
        ffn_norm=None,
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        blocks=(block,),
        embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        lm_head=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        readout_logit=z3,
        norm=zn,
        steering=None,
    )
    pool = SimpleNamespace(
        sparse_mqa=lambda _idx: SimpleNamespace(fp8_kv_cache=False),
        include_donor_indices=False,
    )
    meta = m5_decoder.Mistral5Metadata.allocate(
        tokens, max_seqs=1, max_pages_per_seq=4, device="cpu", shared_page_table=True, use_local_positions=True
    )
    local_ctx = ContextParallel(
        shards=ContextShards.on(0, 2, torch.device("cpu")),
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=False,
        recon=object(),
        recon_buffer=SimpleNamespace(max_superpages=4),
        identity_page_table=torch.zeros((1, 8), dtype=torch.int32),
    )
    dec = m5_decoder.PreparedMistral5Decoder(
        weights,
        pool,
        meta,
        mode="prefill",
        session=SimpleNamespace(),
        workspace=ScratchArena("cpu"),
        stream_overlap=False,
        compute_logits=False,
        runtime=SimpleNamespace(world_size=2),
        context=local_ctx,
    )
    assert dec.use_dcp_recon is False
    assert len(seen_mqa) == 1
    assert seen_mqa[0]["context"] is local_ctx
    assert seen_mqa[0]["has_dcp_scores"] is True


# ---------------------------------------------------------------------------
# Blocker #4: Speculative teardown closes spec_ctx.mtp & side-stream tasks
# ---------------------------------------------------------------------------


def test_spec_ctx_mtp_teardown_closes_side_stream_tasks() -> None:
    """Both _RankCleanup.close() and _collect_close_resources close spec_ctx.mtp and deregister tasks."""
    # Register a synthetic side_streams.Task in _TASKS via a minimal stubbed _MTPLane + PreparedMistral5MTP.
    task = side_streams.Task.__new__(side_streams.Task)
    task.run = lambda i, o: None
    task.purpose = "mistral5-mtp-moe"
    task.handle = next(side_streams._HANDLES)
    task._closed = False
    side_streams._TASKS[task.handle] = task

    lane = SimpleNamespace(_routed_task=task, close=lambda: task.close())
    mtp = object.__new__(PreparedMistral5MTP)
    mtp._decode_lanes = {1: lane}

    # 1. _collect_close_resources includes spec_ctx.mtp so PreparedModel.close() closes it.
    resources = m5_boot._collect_close_resources(
        [],
        (),
        mtp,
    )
    assert mtp in resources

    # 2. _RankCleanup.close() closes decoders (including spec_ctx.mtp) and clears _TASKS.
    cleanup = m5_boot._RankCleanup(torch.device("cpu"))
    cleanup.decoders.append(mtp)
    assert task.handle in side_streams._TASKS
    cleanup.close()
    assert task.handle not in side_streams._TASKS
    assert task._closed is True

    # Also verify _prepare_rank_body statically wires spec_ctx.mtp into cleanup.decoders and _collect_close_resources.
    boot_src = inspect.getsource(m5_boot._prepare_rank_body)
    assert "cleanup.decoders.append(spec_ctx.mtp)" in boot_src
    assert "[spec_ctx.mtp] if spec_ctx is not None" in boot_src


# ---------------------------------------------------------------------------
# Blocker #5: Persistent megakernel SM reservation & portability contracts
# ---------------------------------------------------------------------------


def test_persistent_wrappers_sm_portability_and_non_cooperative_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All Mistral 5 persistent wrappers declare non-cooperative policy, exact SM floors, and fail closed under low SMs."""
    assert m5_gdp.PreparedMistral5GdpWoAr.cooperative_grid_policy is None
    assert m5_finish.PreparedMistral5Finish.cooperative_grid_policy is None
    assert m5_routed.PreparedMistral5RoutedLocal.cooperative_grid_policy is None
    assert m5_routed.PreparedMistral5CompactPrefillExperts.cooperative_grid_policy is None

    assert m5_gdp.gdp_wo_ar_min_compute_sms(4, 4, 4) >= 1
    assert m5_gdp.gdp_wo_ar_min_compute_sms(4, 4, 1) == 4  # ep_parts=4 at M<=16
    assert m5_gdp.gdp_wo_ar_min_compute_sms(32, 32, 1) == 1  # ep_parts=1, world_size=1
    assert m5_finish.finish_min_compute_sms(4, 4, 4, hidden_size=5632, absorb_mwr=False) >= 1
    assert m5_finish.finish_min_compute_sms(4, 4, 4, hidden_size=5632, absorb_mwr=True) > m5_finish.finish_min_compute_sms(
        4, 4, 4, hidden_size=5632, absorb_mwr=False
    )
    assert m5_routed.routed_local_min_compute_sms(0) == 1
    assert m5_routed.routed_local_min_compute_sms(16) == 17
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="reserve_sms"):
            m5_routed.routed_local_min_compute_sms(bad)  # type: ignore[arg-type]

    # Reduced-SM fail-closed fallback on inspect_mistral5_routed_local (and finish/gdp).
    monkeypatch.setattr(m5_routed, "_b12x_decode_is_supported", lambda _dev: True)
    monkeypatch.setattr(m5_routed, "get_active_sm_count", lambda _dev: 8)
    fake_cuda = SimpleNamespace(type="cuda", index=0)

    class _FakeCudaTensor(torch.Tensor):
        pass

    # Verify invalid reserve_sms fails immediately even on CPU.
    with pytest.raises(ValueError, match="reserve_sms"):
        m5_routed.inspect_mistral5_routed_local(
            SimpleNamespace(), SimpleNamespace(), tokens=1, mode="decode", device=torch.device("cpu"), reserve_sms=-2
        )

    # Verify _record_active_sm_requirement forwards min_compute_sms to require_min_compute_sms on CUDA
    # across all four persistent/compact wrappers.
    recorded: list[tuple[int, str]] = []
    for mod in (m5_gdp, m5_finish, m5_routed):
        monkeypatch.setattr(
            mod,
            "require_min_compute_sms",
            lambda min_sms, *, device, stream, owner: recorded.append((min_sms, owner)),
        )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: object())

    stub_gdp = object.__new__(m5_gdp.PreparedMistral5GdpWoAr)
    stub_gdp.device = fake_cuda
    stub_gdp._runner = None
    stub_gdp.spec = SimpleNamespace(compile_max_tokens=4, tokens=4, world_size=4)
    assert stub_gdp._record_active_sm_requirement(4) == m5_gdp.gdp_wo_ar_min_compute_sms(4, 4, 4)

    stub_fin = object.__new__(m5_finish.PreparedMistral5Finish)
    stub_fin.device = fake_cuda
    stub_fin._runner = None
    stub_fin.spec = SimpleNamespace(
        compile_max_tokens=4, tokens=4, world_size=4, hidden_size=5632, absorb_mwr=False
    )
    assert stub_fin._record_active_sm_requirement(4) == m5_finish.finish_min_compute_sms(
        4, 4, 4, hidden_size=5632, absorb_mwr=False
    )

    stub_rl = object.__new__(m5_routed.PreparedMistral5RoutedLocal)
    stub_rl.device = fake_cuda
    stub_rl.reserve_sms = 12
    assert stub_rl._record_active_sm_requirement() == 13

    stub_cp = object.__new__(m5_routed.PreparedMistral5CompactPrefillExperts)
    stub_cp.device = fake_cuda
    stub_cp.reserve_sms = 8
    assert stub_cp._record_active_sm_requirement() == 9

    assert [owner for _, owner in recorded] == [
        "PreparedMistral5GdpWoAr",
        "PreparedMistral5Finish",
        "PreparedMistral5RoutedLocal",
        "PreparedMistral5CompactPrefillExperts",
    ]


def test_persistent_routed_and_compact_prefill_propagate_reserve_sms_and_arena_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedMistral5RoutedLocal and PreparedMistral5CompactPrefillExperts honor ScratchArena reserve_sms & register_parallel."""
    monkeypatch.setattr(m5_routed, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(m5_routed, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        m5_routed,
        "compute_mistral5_routed_scratch_layout",
        lambda **kw: SimpleNamespace(sync_bytes=256, work_bytes=1024),
    )
    monkeypatch.setattr(
        m5_routed,
        "compute_mistral5_sparse_prefill_scratch_layout",
        lambda **kw: SimpleNamespace(work_bytes=1024),
    )

    arena = ScratchArena("cpu", min_reserve_sms=12)
    spec = m5_routed.Mistral5RoutedLocalSpec(
        device=torch.device("cpu"),
        hidden_size=512,
        latent_dim=256,
        inter_local=128,
        experts=16,
        top_k=2,
        tokens=4,
        compile_max_tokens=4,
        weight_pack="mxfp4",
        csf_inline=False,
        has_bias=False,
        bias_is_bf16=False,
        bias_in_logit_space=True,
        ascending_tie_break=True,
        active_mode=m5_routed.M5_ACTIVE_ALL,
        routed_scale=1.0,
        clamp_scale=16.0,
    )
    tensors = {
        "gate_w": torch.zeros((16, 512), dtype=torch.bfloat16),
        "router_biases": None,
        "down_w": torch.zeros((256, 512), dtype=torch.bfloat16),
        "w1_rp": torch.zeros((16, 128, 128), dtype=torch.uint8),
        "w1_sfb": torch.zeros((16, 128, 8), dtype=torch.uint8),
        "alpha1": torch.ones((16,), dtype=torch.float32),
        "w2_rp": torch.zeros((16, 256, 64), dtype=torch.uint8),
        "w2_sfb": torch.zeros((16, 256, 4), dtype=torch.uint8),
        "alpha2": torch.ones((16,), dtype=torch.float32),
    }
    rl = m5_routed.PreparedMistral5RoutedLocal(
        spec,
        tensors,
        session=SimpleNamespace(),
        workspace=arena,
        name="rl.test",
        reserve_sms=4,
    )
    # Must inherit arena.min_reserve_sms=12 rather than keeping 4.
    assert rl.reserve_sms == 12
    assert rl.plan.query.reserve_sms == 12
    assert rl.min_compute_sms() == 13
    # Parallel collective needing <= 12 SMs succeeds; needing > 12 SMs fails closed!
    coll_plan = object()
    arena.register_parallel(coll_plan, rl.plan, reserve_sms=12)
    with pytest.raises(ValueError, match="reserve_sms"):
        arena.register_parallel(object(), rl.plan, reserve_sms=16)

    # PreparedMistral5CompactPrefillExperts must ALSO propagate reserve_sms (never `del reserve_sms`).
    compact_w = Mistral5CompactMoEWeights(
        w1_rp=torch.zeros((16,), dtype=torch.uint8),
        w1_csf_storage=torch.zeros((16,), dtype=torch.uint8),
        w1_csf_codes_off=0,
        w1_csf_pb_off=0,
        w1_csf_off_off=0,
        w1_csf_rec_off=0,
        expert_n128_off=torch.zeros((17,), dtype=torch.int32),
        expert_k_live=torch.zeros((16,), dtype=torch.int32),
        expert_k_off=torch.zeros((17,), dtype=torch.int32),
        w2_t=torch.zeros((16,), dtype=torch.uint8),
        w2_s_row=torch.zeros((16,), dtype=torch.uint8),
        alpha1=torch.ones((16,), dtype=torch.float32),
        alpha2=torch.ones((16,), dtype=torch.float32),
        experts=16,
        latent_dim=256,
        inter_local=128,
        w2_format="e4m1",
        weight_pack="mxfp4",
        dead_frac=0.2,
        total_n128=16,
        total_k_live=2048,
        w1_csf_pages=0,
        w1_csf_prefixes=0,
        w1_csf_code_bytes=0,
    )
    arena2 = ScratchArena("cpu", min_reserve_sms=10)
    prefill_op = m5_routed.PreparedMistral5CompactPrefillExperts(
        torch.zeros((8, 256), dtype=torch.bfloat16),
        compact_w,
        torch.zeros((8, 2), dtype=torch.int32),
        torch.ones((8, 2), dtype=torch.float32),
        torch.zeros((8, 256), dtype=torch.bfloat16),
        session=SimpleNamespace(),
        name="compact_prefill.test",
        workspace=arena2,
        reserve_sms=6,
    )
    assert prefill_op.reserve_sms == 10
    assert prefill_op.plan.query.reserve_sms == 10
    assert prefill_op.min_compute_sms() == 11
    arena2.register_parallel(object(), prefill_op.plan, reserve_sms=10)
    with pytest.raises(ValueError, match="reserve_sms"):
        arena2.register_parallel(object(), prefill_op.plan, reserve_sms=12)

    # _MTPCollectives exposes dim_all_reduce_plan for _MTPLane overlap registration.
    fake_ar = SimpleNamespace(single=False, plan="mtp_dim_ar_plan", runtime="rt")
    coll_obj = object.__new__(m5_boot._MTPCollectives)
    coll_obj._dim_ar = {4: fake_ar}
    assert coll_obj.dim_all_reduce_plan(4) == ("mtp_dim_ar_plan", "rt")
    assert coll_obj.dim_all_reduce_plan(8) is None


# ---------------------------------------------------------------------------
# Blocker #7: --moe-w2-compact VRAM planning & validation guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "world_size", "mode", "draft_tokens"),
    [
        ("nemochonk-flash", 4, "auto", 3),
        ("nemochonk-flash", 4, "e4m1", 3),
        ("nemochonk-flash", 4, "e3m1", 3),
        ("nemochonk-flash", 4, "auto", 0),
        ("nemochonk-flash", 8, "auto", 3),
        ("nemochonk-nano", 1, "auto", 3),
        ("nemochonk-nano", 2, "e4m1", 3),
        ("nemochonk-nano", 4, "e3m1", 0),
    ],
)
def test_moe_w2_compact_adjust_weights_bytes_invariant_to_csf_flag(
    alias: str, world_size: int, mode: str, draft_tokens: int
) -> None:
    """adjust_weights_bytes gives identical VRAM budgets whether --expert-scale-compression csf is passed or omitted."""
    ckpt = _checkpoint(alias)
    spec = SpeculationParameters(draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=64)
    base_bytes = RECIPE.base_weights_bytes(ckpt, world_size, spec)

    p_no_csf = replace(
        Mistral5Parameters(),
        speculation=spec,
        moe_w2_compact=mode,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    p_with_csf = replace(
        Mistral5Parameters(),
        speculation=spec,
        moe_w2_compact=mode,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    ctx_no = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=world_size, root=p_no_csf, gpus=(_gpu(),) * world_size)
    ctx_csf = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=world_size, root=p_with_csf, gpus=(_gpu(),) * world_size)

    bytes_no_csf = p_no_csf.adjust_weights_bytes(base_bytes, ctx_no)
    bytes_with_csf = p_with_csf.adjust_weights_bytes(base_bytes, ctx_csf)
    assert bytes_no_csf == bytes_with_csf


def test_moe_w2_compact_validation_guards() -> None:
    """--moe-w2-compact validates SM120/SM121, offload/extents_dir, PreparationConfig, and Mistral5Weights.load."""
    flash = _checkpoint("nemochonk-flash")
    p_compact = replace(Mistral5Parameters(), moe_w2_compact="auto")

    # SM120 and SM121 pass validation.
    for cap in ((12, 0), (12, 1)):
        ctx_ok = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_compact, gpus=(_gpu(cap),) * 4)
        p_compact.validate(ctx_ok)

    # SM103 rejected cleanly.
    ctx_sm103 = ParameterContext(
        recipe=RECIPE, checkpoint=flash, world_size=4, root=p_compact, gpus=(_gpu((10, 3)),) * 4
    )
    with pytest.raises(UsageError, match="SM120/121"):
        p_compact.validate(ctx_sm103)

    # --enable-offload rejected.
    p_offload = replace(
        p_compact,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
    )
    ctx_offload = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_offload, gpus=(_gpu(),) * 4)
    with pytest.raises(UsageError, match="--enable-offload"):
        p_offload.validate(ctx_offload)

    # --offload-extents-dir rejected even if enabled=False.
    p_extents = replace(
        p_compact,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=False, extents_dir="/tmp/extents"),
    )
    ctx_extents = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_extents, gpus=(_gpu(),) * 4)
    with pytest.raises(UsageError, match="--offload-extents-dir"):
        p_extents.validate(ctx_extents)

    # PreparationConfig.__post_init__ validates mode and rejects offload/extents_dir.
    with pytest.raises(ValueError, match="moe_w2_compact must be"):
        m5_boot.PreparationConfig(parameters=replace(m5_boot._default_parameters(), moe_w2_compact="bogus"))
    with pytest.raises(ValueError, match="incompatible with tiered MoE offload"):
        m5_boot.PreparationConfig(
            parameters=replace(
                m5_boot._default_parameters(),
                moe_w2_compact="auto",
                tiered_moe_offload=TieredMoeOffloadParameters(enabled=False, extents_dir="/tmp/extents"),
            )
        )

    # Mistral5Weights.load fails closed on prepare_b12x_moe=False, non-SM120/121 device, and tiered_packer.
    with pytest.raises(ValueError, match="requires prepare_b12x_moe=True"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=False,
            moe_w2_compact="auto",
        )
    with pytest.raises(ValueError, match="requires an SM120/SM121 CUDA device"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=True,
            moe_w2_compact="auto",
        )
    with pytest.raises(ValueError, match="cannot be combined with tiered_packer"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=True,
            moe_w2_compact="auto",
            tiered_packer=object(),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Should-Fix #1: Disjoint vs in-place noalias dispatch in merge_owned_topk
# ---------------------------------------------------------------------------


def test_merge_owned_topk_dispatches_disjoint_vs_inplace_and_rejects_partial_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """merge_owned_topk routes aliased identical buffers to single-pointer kernel and rejects partial overlap."""
    launched: list[object] = []
    monkeypatch.setattr(m5_dcp, "_launch", lambda kernel, *_a, **_kw: launched.append(kernel))

    shards = ContextShards.on(0, 2, torch.device("cpu"))
    gathered = torch.zeros((2, 4, 2048), dtype=torch.float32)
    lens = torch.full((4,), 1024, dtype=torch.int32)
    sel = torch.zeros((4, 2048), dtype=torch.int32)
    disjoint_out = torch.zeros((4, 2048), dtype=torch.int32)

    m5_dcp.merge_owned_topk(gathered, sel, lens, disjoint_out, shards)
    m5_dcp.merge_owned_topk(gathered, sel, lens, sel, shards)
    assert launched == [m5_dcp._merge_owned_topk_kernel, m5_dcp._merge_owned_topk_inplace_kernel]

    # Partial overlap must fail closed with ValueError.
    big = torch.zeros((6, 2048), dtype=torch.int32)
    with pytest.raises(ValueError, match="disjoint or the exact same slice"):
        m5_dcp.merge_owned_topk(gathered, big[:4], lens, big[2:6], shards)


# ---------------------------------------------------------------------------
# Subtract/Simplify #1: No duplicate expert_scale_compression in bootstrap.py
# ---------------------------------------------------------------------------


def test_no_duplicate_expert_scale_compression_in_bootstrap() -> None:
    """PreparationConfig defines expert_scale_compression once and _preparation_identities sets it once."""
    boot_path = Path(m5_boot.__file__).resolve()
    tree = ast.parse(boot_path.read_text(encoding="utf-8"))

    prop_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PreparationConfig":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "expert_scale_compression":
                    prop_count += 1
    assert prop_count == 1

    id_src = inspect.getsource(m5_boot._preparation_identities)
    assert id_src.count('tuning_payload["expert_scale_compression"]') == 1
    assert id_src.count('tuning_payload["moe_w2_compact"]') == 1
