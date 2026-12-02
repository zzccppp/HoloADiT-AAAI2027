import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_sparse import SparseTensor


def to_block(inputs, n_nodes):
    blocks = []
    for h in range(inputs.size(1)):
        (feat_list, cnt) = ([], 0)
        for n in n_nodes:
            feat_list.append(inputs[cnt : cnt + n, h])
            cnt += n
        blocks.append(torch.block_diag(*feat_list))
    return torch.stack(blocks, dim=1)


def unpack_block(inputs, n_col, n_nodes):
    unblocks = []
    for h in range(inputs.size(1)):
        (feat_list, cnt, start_col) = ([], 0, 0)
        for n in n_nodes:
            feat_list.append(inputs[cnt : cnt + n, h, start_col : start_col + n_col])
            cnt += n
            start_col += n_col
        unblocks.append(torch.cat(feat_list, dim=0))
    return torch.stack(unblocks, dim=1)


def batch_repeat(inputs, n_col, n_nodes):
    (x_list, cnt) = ([], 0)
    for n in n_nodes:
        x_list.append(inputs[:, cnt : cnt + n_col].repeat(n, 1, 1))
        cnt += n_col
    return torch.cat(x_list, dim=0)


def norm_adj_comp(num_nodes, edge_index, edge_weight=None, add_self_loops=True):
    if add_self_loops:
        (edge_index_n, edge_weight_n) = gcn_norm(
            edge_index,
            edge_weight,
            num_nodes=num_nodes,
            add_self_loops=True,
            improved=False,
        )
    else:
        (row, col) = edge_index
        edge_index_n = edge_index
        edge_weight_n = (
            torch.ones(edge_index.shape[1], dtype=torch.float, device=edge_index.device)
            if edge_weight is None
            else edge_weight
        )
    (row, col) = edge_index_n
    adj_t = SparseTensor(
        row=col, col=row, value=edge_weight_n, sparse_sizes=(num_nodes, num_nodes)
    )
    if not add_self_loops:
        deg = adj_t.sum(dim=1).float()
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        adj_t = deg_inv_sqrt.view(-1, 1) * adj_t * deg_inv_sqrt.view(1, -1)
    return adj_t


def gcn_conv_m(x, adj_t):
    (M, N, H, D) = x.shape
    x_r = x.transpose(0, 1).contiguous().reshape(N, M * H * D)
    out = adj_t @ x_r
    return out.reshape(N, M, H, D).transpose(0, 1).contiguous()


def attn_conv_m_per_anchor(qs, ks, vs, n_nodes=None, block_wise=False):
    (M, N, H, D) = vs.shape
    if block_wise:
        assert n_nodes is not None, "block_wise=True requires n_nodes"
        out = torch.empty_like(vs)
        start = 0
        for n in n_nodes.tolist():
            sl = slice(start, start + n)
            (q_g, k_g, v_g) = (qs[:, sl], ks[:, sl], vs[:, sl])
            kvs = torch.einsum("mnhd,mnhe->mhde", k_g, v_g)
            qkvs = torch.einsum("mnhd,mhde->mnhe", q_g, kvs)
            num = qkvs + v_g.sum(dim=1, keepdim=True)
            ks_sum = k_g.sum(dim=1)
            den = torch.einsum("mnhd,mhd->mnh", q_g, ks_sum).unsqueeze(-1) + n
            out[:, sl] = num / den.clamp(min=1e-06)
            start += n
        return out
    else:
        kvs = torch.einsum("mnhd,mnhe->mhde", ks, vs)
        qkvs = torch.einsum("mnhd,mhde->mnhe", qs, kvs)
        vs_sum = vs.sum(dim=1, keepdim=True)
        num = qkvs + vs_sum
        ks_sum = ks.sum(dim=1)
        qks_sum = torch.einsum("mnhd,mhd->mnh", qs, ks_sum).unsqueeze(-1)
        den = qks_sum + N
    return num / den.clamp(min=1e-06)


class HoloADiTLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_heads: int = 1,
        beta: float = 0.5,
        K_order: int = 4,
        init_gamma: float = 0.5,
        init_eta: float = 0.5,
        indicator_mode: str = "additive",
        add_self_loops: bool = True,
    ):
        super().__init__()
        assert indicator_mode in ("additive", "concat")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.beta = beta
        self.K_order = K_order
        self.indicator_mode = indicator_mode
        self.add_self_loops = add_self_loops
        if indicator_mode == "concat":
            qk_in_dim = in_channels + 1
        else:
            qk_in_dim = in_channels
        self.Wq = nn.Linear(qk_in_dim, in_channels * num_heads, bias=False)
        self.Wk = nn.Linear(qk_in_dim, in_channels * num_heads, bias=False)
        if indicator_mode == "additive":
            self.W_ind = nn.Linear(1, in_channels, bias=False)
        self._gamma_raw = nn.Parameter(torch.tensor(self._inv_softplus(init_gamma)))
        self._eta_raw = nn.Parameter(torch.tensor(self._inv_softplus(init_eta)))
        self.r = nn.Parameter(torch.empty(num_heads, in_channels))
        self.Wo = nn.Linear(in_channels * num_heads * (K_order + 1), out_channels)
        self.reset_parameters()

    @staticmethod
    def _inv_softplus(y: float, eps: float = 1e-05) -> float:
        return float(torch.log(torch.tensor(y + eps).exp() - 1.0 + eps))

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Wq.weight)
        nn.init.xavier_uniform_(self.Wk.weight)
        nn.init.xavier_uniform_(self.r.unsqueeze(0)).squeeze(0)
        if self.indicator_mode == "additive":
            nn.init.xavier_uniform_(self.W_ind.weight)
        self.Wo.reset_parameters()

    @property
    def gamma(self):
        return F.softplus(self._gamma_raw)

    @property
    def eta(self):
        return F.softplus(self._eta_raw)

    def _compute_per_anchor_qk(self, x, anchors):
        M = anchors.size(0)
        if x.dim() == 2:
            (N, D) = x.shape
            x_base = x.unsqueeze(0).expand(M, -1, -1)
        else:
            (_, N, D) = x.shape
            x_base = x
        anchor_index = torch.arange(M, device=anchors.device)
        if self.indicator_mode == "additive":
            indicator = torch.zeros(M, N, 1, device=x.device, dtype=x_base.dtype)
            indicator[anchor_index, anchors, 0] = 1.0
            ind_embed = self.W_ind(indicator)
            x_aug = x_base + ind_embed
        else:
            indicator = torch.zeros(M, N, 1, device=x.device, dtype=x_base.dtype)
            indicator[anchor_index, anchors, 0] = 1.0
            x_aug = torch.cat([x_base, indicator], dim=-1)
        q = self.Wq(x_aug).reshape(M, N, self.num_heads, self.in_channels)
        k = self.Wk(x_aug).reshape(M, N, self.num_heads, self.in_channels)
        qs = F.normalize(q, p=2, dim=-1)
        ks = F.normalize(k, p=2, dim=-1)
        return (qs, ks)

    def forward(
        self, x, edge_index, anchors, edge_weight=None, n_nodes=None, block_wise=False
    ):
        M = anchors.size(0)
        if x.dim() == 3:
            x_initial = x
            N = x.size(1)
        else:
            x_initial = x.unsqueeze(0).expand(M, -1, -1)
            N = x.size(0)
        (qs, ks) = self._compute_per_anchor_qk(x, anchors)
        adj_t = norm_adj_comp(N, edge_index, edge_weight, self.add_self_loops)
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
        x_out = self.Wo(all_steps)
        return x_out


class HoloADiT(nn.Module):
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
    ):
        super().__init__()
        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn
        self.residual = use_residual
        self.num_layers = num_layers
        self.fcs = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        self.bns = nn.ModuleList([nn.LayerNorm(hidden_channels)])
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HoloADiTLayer(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    num_heads=num_heads,
                    beta=beta,
                    K_order=K_order,
                    init_gamma=init_gamma,
                    init_eta=init_eta,
                    indicator_mode=indicator_mode,
                    add_self_loops=add_self_loops,
                )
            )
            self.bns.append(nn.LayerNorm(hidden_channels))
        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        for fc in self.fcs:
            fc.reset_parameters()

    def forward(
        self, x, edge_index, anchors, batch=None, edge_weight=None, block_wise=False
    ):
        n_nodes = (
            torch_scatter.scatter(torch.ones_like(batch), batch).long()
            if block_wise and batch is not None
            else None
        )
        x = self.fcs[0](x)
        if self.use_bn:
            x = self.bns[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i in range(self.num_layers):
            x_new = self.convs[i](
                x, edge_index, anchors, edge_weight, n_nodes, block_wise
            )
            if self.residual:
                x_new = x_new + (x if x.dim() == 3 else x.unsqueeze(0))
            if self.use_bn:
                x_new = self.bns[i + 1](x_new)
            x_new = self.activation(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            x = x_new
        return x


class NodeClassifier(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        hidden_channels: int,
        out_channels: int,
        use_linear_classifier: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        if use_linear_classifier:
            self.classifier = nn.Linear(hidden_channels, out_channels)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels),
            )

    def forward(
        self,
        x,
        edge_index,
        anchors,
        batch=None,
        edge_weight=None,
        block_wise=False,
        return_hard_vote=False,
    ):
        emb = self.base_model(x, edge_index, anchors, batch, edge_weight, block_wise)
        logits = self.classifier(emb)
        avg_logits = logits.mean(dim=0)
        if return_hard_vote and (not self.training):
            preds = logits.argmax(dim=-1)
            (majority_vote, _) = torch.mode(preds, dim=0)
            return majority_vote
        return avg_logits


class RegressionModel(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        hidden_channels: int,
        out_channels: int = 1,
        is_link_task: bool = False,
        train_head_only: bool = False,
        value_range=None,
        dropout: float = 0.0,
        edge_interaction: str = "multi_channel",
    ):
        super().__init__()
        self.base_model = base_model
        self.is_link_task = is_link_task
        self.value_range = value_range
        self.dropout = dropout
        self.edge_interaction = edge_interaction
        self.train_head_only = train_head_only
        if is_link_task:
            if edge_interaction == "prod":
                reg_in_dim = hidden_channels
            elif edge_interaction == "concat":
                reg_in_dim = hidden_channels * 3
            elif edge_interaction == "bilinear":
                self.W_bilinear = nn.Bilinear(
                    hidden_channels, hidden_channels, hidden_channels
                )
                reg_in_dim = hidden_channels
            elif edge_interaction == "multi_channel":
                self.edge_proj = nn.Sequential(
                    nn.Linear(hidden_channels * 3, hidden_channels),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_channels, hidden_channels),
                )
                reg_in_dim = hidden_channels
            else:
                raise ValueError(f"Unknown edge_interaction: {edge_interaction}")
            self.regressor = nn.Sequential(
                nn.Linear(reg_in_dim, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.regressor = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        if train_head_only:
            for p in self.base_model.parameters():
                p.requires_grad_(False)

    def get_trainable_head_params(self):
        params = list(self.regressor.parameters())
        if self.is_link_task:
            if self.edge_interaction == "bilinear":
                params += list(self.W_bilinear.parameters())
            elif self.edge_interaction == "multi_channel":
                params += list(self.edge_proj.parameters())
        return params

    def _edge_repr(self, emb, tuples_coo):
        tuple_repr = emb[:, tuples_coo, :]
        u = tuple_repr[:, 0, :]
        v = tuple_repr[:, 1, :]
        if self.edge_interaction == "prod":
            edge_feat = u * v
            return edge_feat.mean(dim=0)
        elif self.edge_interaction == "concat":
            edge_feat = torch.cat([u, v, u * v], dim=-1)
            return edge_feat.mean(dim=0)
        elif self.edge_interaction == "bilinear":
            edge_feat = self.W_bilinear(u, v)
            return edge_feat.mean(dim=0)
        elif self.edge_interaction == "multi_channel":
            per_anchor_feat = torch.cat([u, v, u * v], dim=-1)
            per_anchor_edge = self.edge_proj(per_anchor_feat)
            return per_anchor_edge.mean(dim=0)

    def forward(self, x, edge_index, anchors, tuples_coo, batch=None, edge_weight=None):
        with torch.set_grad_enabled(not self.train_head_only and self.training):
            emb = self.base_model(x, edge_index, anchors, batch, edge_weight)
            if self.is_link_task:
                final_repr = self._edge_repr(emb, tuples_coo)
            else:
                tuple_repr = emb[:, tuples_coo, :].prod(dim=1)
                final_repr = tuple_repr.mean(dim=0)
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
            final_repr = tuple_repr.mean(dim=0)
        preds = self.regressor(final_repr)
        if preds.size(-1) == 1:
            preds = preds.squeeze(-1)
        if self.value_range is not None and (not self.training):
            preds = preds.clamp(*self.value_range)
        return preds
