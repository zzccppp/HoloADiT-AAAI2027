from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor
from holoadit.models.holoadit import (
    HoloADiTLayer,
    HoloADiT,
    RegressionModel,
    attn_conv_m_per_anchor,
    gcn_conv_m,
)


def _rw_norm_adj(num_nodes, edge_index, edge_weight=None):
    (row, col) = edge_index
    val = (
        torch.ones(edge_index.size(1), device=edge_index.device)
        if edge_weight is None
        else edge_weight
    )
    adj_t = SparseTensor(
        row=col, col=row, value=val, sparse_sizes=(num_nodes, num_nodes)
    )
    deg = adj_t.sum(dim=1).to(torch.float)
    deg_inv = deg.pow(-1.0)
    deg_inv[deg_inv == float("inf")] = 0
    return deg_inv.view(-1, 1) * adj_t


class ControlledHoloADiTLayer(HoloADiTLayer):
    def __init__(
        self,
        *args,
        qk_mode: str = "per_anchor",
        use_gamma: bool = True,
        use_source: bool = True,
        norm_mode: str = "sym",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert qk_mode in ("per_anchor", "shared")
        assert norm_mode in ("sym", "rw")
        self.qk_mode = qk_mode
        self.use_gamma = use_gamma
        self.use_source = use_source
        self.norm_mode = norm_mode

    @property
    def gamma(self):
        if self.use_gamma:
            return F.softplus(self._gamma_raw)
        return self._gamma_raw.new_zeros(())

    @property
    def eta(self):
        if self.use_source:
            return F.softplus(self._eta_raw)
        return self._eta_raw.new_zeros(())

    def _compute_per_anchor_qk(self, x, anchors):
        if self.qk_mode == "per_anchor":
            return super()._compute_per_anchor_qk(x, anchors)
        M = anchors.size(0)
        if x.dim() == 2:
            (N, _D) = x.shape
            x_base = x.unsqueeze(0).expand(M, -1, -1)
        else:
            (_, N, _D) = x.shape
            x_base = x
        if self.indicator_mode == "additive":
            x_aug = x_base
        else:
            zero_ind = torch.zeros(M, N, 1, device=x.device, dtype=x_base.dtype)
            x_aug = torch.cat([x_base, zero_ind], dim=-1)
        q = self.Wq(x_aug).reshape(M, N, self.num_heads, self.in_channels)
        k = self.Wk(x_aug).reshape(M, N, self.num_heads, self.in_channels)
        qs = F.normalize(q, p=2, dim=-1)
        ks = F.normalize(k, p=2, dim=-1)
        return (qs, ks)

    def forward(
        self, x, edge_index, anchors, edge_weight=None, n_nodes=None, block_wise=False
    ):
        if self.norm_mode == "sym":
            return super().forward(
                x, edge_index, anchors, edge_weight, n_nodes, block_wise
            )
        M = anchors.size(0)
        if x.dim() == 3:
            x_initial = x
            N = x.size(1)
        else:
            x_initial = x.unsqueeze(0).expand(M, -1, -1)
            N = x.size(0)
        (qs, ks) = self._compute_per_anchor_qk(x, anchors)
        adj_t = _rw_norm_adj(N, edge_index, edge_weight)
        Z_real_0 = x_initial.unsqueeze(2).expand(-1, -1, self.num_heads, -1).clone()
        Z_src_0 = self.r.unsqueeze(0).unsqueeze(0).expand(M, 1, -1, -1).clone()
        seq_list = [Z_real_0]
        Z_real = Z_real_0
        anchor_index = torch.arange(M, device=anchors.device)
        for _ in range(self.K_order):
            attn_out = attn_conv_m_per_anchor(qs, ks, Z_real, n_nodes, block_wise)
            gcn_out = self.beta * gcn_conv_m(Z_real, adj_t)
            anchor_vals = self.gamma * Z_real[anchor_index, anchors]
            gamma_term = torch.zeros_like(Z_real)
            gamma_term[anchor_index, anchors] = anchor_vals
            src_inject = self.eta * Z_src_0.squeeze(1)
            src_term = torch.zeros_like(Z_real)
            src_term[anchor_index, anchors] = src_inject
            Z_real = attn_out + gcn_out + gamma_term + src_term
            seq_list.append(Z_real)
        all_steps = torch.cat(seq_list, dim=-1)
        all_steps = all_steps.reshape(
            M, N, self.num_heads * self.in_channels * (self.K_order + 1)
        )
        return self.Wo(all_steps)


class ControlledHoloADiT(HoloADiT):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 1,
        num_heads: int = 1,
        K_order: int = 3,
        beta: float = 0.5,
        init_gamma: float = 0.5,
        init_eta: float = 0.5,
        dropout: float = 0.5,
        use_bn: bool = True,
        use_residual: bool = True,
        indicator_mode: str = "additive",
        add_self_loops: bool = True,
        qk_mode: str = "per_anchor",
        use_gamma: bool = True,
        use_source: bool = True,
        norm_mode: str = "sym",
    ):
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            num_heads=num_heads,
            K_order=K_order,
            beta=beta,
            init_gamma=init_gamma,
            init_eta=init_eta,
            dropout=dropout,
            use_bn=use_bn,
            use_residual=use_residual,
            indicator_mode=indicator_mode,
            add_self_loops=add_self_loops,
        )
        self.convs = nn.ModuleList(
            [
                ControlledHoloADiTLayer(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    num_heads=num_heads,
                    beta=beta,
                    K_order=K_order,
                    init_gamma=init_gamma,
                    init_eta=init_eta,
                    indicator_mode=indicator_mode,
                    add_self_loops=add_self_loops,
                    qk_mode=qk_mode,
                    use_gamma=use_gamma,
                    use_source=use_source,
                    norm_mode=norm_mode,
                )
                for _ in range(num_layers)
            ]
        )
        self.reset_parameters()


class ControlledRegressionModel(RegressionModel):
    def __init__(self, *args, reduce: str = "mean", **kwargs):
        super().__init__(*args, **kwargs)
        assert reduce in ("mean", "sum", "scaled_sum")
        self.reduce = reduce

    def _reduce_anchors(self, tuple_repr, n_nodes):
        if self.reduce == "mean":
            return tuple_repr.mean(dim=0)
        if self.reduce == "sum":
            return tuple_repr.sum(dim=0)
        return tuple_repr.mean(dim=0) * float(n_nodes)

    def forward(self, x, edge_index, anchors, tuples_coo, batch=None, edge_weight=None):
        with torch.set_grad_enabled(not self.train_head_only and self.training):
            emb = self.base_model(x, edge_index, anchors, batch, edge_weight)
            if self.is_link_task:
                final_repr = self._edge_repr(emb, tuples_coo)
            else:
                tuple_repr = emb[:, tuples_coo, :].prod(dim=1)
                final_repr = self._reduce_anchors(tuple_repr, emb.size(1))
        preds = self.regressor(final_repr)
        if preds.size(-1) == 1:
            preds = preds.squeeze(-1)
        if self.value_range is not None and (not self.training):
            preds = preds.clamp(*self.value_range)
        return preds

    def forward_from_cache(self, emb, tuples_coo):
        if self.is_link_task:
            final_repr = self._edge_repr(emb, tuples_coo)
        else:
            tuple_repr = emb[:, tuples_coo, :].prod(dim=1)
            final_repr = self._reduce_anchors(tuple_repr, emb.size(1))
        preds = self.regressor(final_repr)
        if preds.size(-1) == 1:
            preds = preds.squeeze(-1)
        if self.value_range is not None and (not self.training):
            preds = preds.clamp(*self.value_range)
        return preds
