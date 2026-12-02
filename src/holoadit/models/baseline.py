import torch.nn as nn
from holoadit.models.advdifformer import AdvDIFFormer


class AdvDIFFormerRegressor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int = 1,
        num_layers: int = 1,
        num_heads: int = 1,
        K_order: int = 1,
        beta: float = 0.2,
        theta: float = 1.0,
        solver: str = "series",
        dropout: float = 0.0,
        use_bn: bool = False,
        use_residual: bool = False,
    ):
        super().__init__()
        self.body = AdvDIFFormer(
            in_channels,
            hidden_channels,
            hidden_channels,
            num_layers=num_layers,
            num_heads=num_heads,
            solver=solver,
            K_order=K_order,
            beta=beta,
            theta=theta,
            dropout=dropout,
            use_bn=use_bn,
            use_residual=use_residual,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(
        self, x, edge_index, anchors=None, tuples_coo=None, batch=None, edge_weight=None
    ):
        h = self.body(x, edge_index)
        pred = self.head(h).squeeze(-1)
        if tuples_coo is not None:
            sel = pred[tuples_coo]
            pred = sel.prod(dim=0) if sel.size(0) > 1 else sel.squeeze(0)
        return pred
