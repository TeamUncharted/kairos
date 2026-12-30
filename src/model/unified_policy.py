import inspect
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# torch-geometric 2.8 calls typing._eval_type with 3 arguments while building its
# message inspector. Python 3.14+ made type_params a required 4th argument, so the
# inspector raises TypeError. Forward the old call with an empty type_params tuple.
_orig_eval_type = typing._eval_type
_eval_params = inspect.signature(_orig_eval_type).parameters
if "type_params" in _eval_params and _eval_params["type_params"].default is inspect.Parameter.empty:
    def _compat_eval_type(value, globalns, localns, type_params=None, *args, **kwargs):
        if type_params is None:
            type_params = ()
        return _orig_eval_type(value, globalns, localns, type_params, *args, **kwargs)
    typing._eval_type = _compat_eval_type

from torch_geometric.nn import GATv2Conv

from src.env.graph_builder import MAX_GREEN_PHASES
from src.env.sumo_env import NODE_FEATURE_DIM, PHASE_FEAT_DIM


class UnifiedTrafficActorCritic(nn.Module):
    def __init__(
        self,
        in_features: int = NODE_FEATURE_DIM,
        phase_feat_dim: int = PHASE_FEAT_DIM,
        edge_dim: int = 3,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.0,
        residual_bound: float = 1.15,
        fixed_physics_scale: float = 2.0,
        use_gnn: bool = True,
        use_gru: bool = True,
        use_prior: bool = True,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})")
        self.in_features = in_features
        self.phase_feat_dim = phase_feat_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout = dropout
        self.residual_bound = residual_bound
        self.use_gnn = bool(use_gnn)
        self.use_gru = bool(use_gru)
        self.use_prior = bool(use_prior)
        self.register_buffer("physics_scale", torch.tensor(fixed_physics_scale, dtype=torch.float32))

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        if self.use_gnn:
            self.gat1 = GATv2Conv(
                hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim,
                dropout=dropout, add_self_loops=False,
            )
            self.gat2 = GATv2Conv(
                hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim,
                dropout=dropout, add_self_loops=False,
            )
        else:
            self.mlp1 = nn.Linear(hidden_dim, hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        if self.use_gru:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.no_gru_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )

        self.phase_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2 + phase_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        if self.use_prior:
            nn.init.zeros_(self.phase_scorer[-1].weight)
            nn.init.zeros_(self.phase_scorer[-1].bias)
        else:
            nn.init.orthogonal_(self.phase_scorer[-1].weight, gain=0.01)
            nn.init.zeros_(self.phase_scorer[-1].bias)

        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def get_config(self) -> dict:
        return {
            "in_features": self.in_features,
            "phase_feat_dim": self.phase_feat_dim,
            "edge_dim": self.edge_dim,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "dropout": self.dropout,
            "residual_bound": self.residual_bound,
            "fixed_physics_scale": float(self.physics_scale.item()),
            "use_gnn": self.use_gnn,
            "use_gru": self.use_gru,
            "use_prior": self.use_prior,
        }

    def init_hidden(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((num_nodes, self.hidden_dim), dtype=torch.float32, device=device)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        action_mask: torch.Tensor,
        hidden_state: torch.Tensor = None,
        return_delta: bool = False,
        residual_scale=1.0,
    ):
        num_nodes = node_features.size(0)
        if hidden_state is None:
            hidden_state = self.init_hidden(num_nodes, node_features.device)

        node_in = node_features.clone()
        # Emergency preemption is handled by the rule-based path, not the policy.
        node_in[:, 9] = 0.0
        x = self.input_proj(node_in)

        if self.use_gnn:
            h1 = F.silu(self.gat1(x, edge_index, edge_attr))
            x = self.norm1(x + h1)
            h2 = F.silu(self.gat2(x, edge_index, edge_attr))
            x = self.norm2(x + h2)
        else:
            h1 = F.silu(self.mlp1(x))
            x = self.norm1(x + h1)
            h2 = F.silu(self.mlp2(x))
            x = self.norm2(x + h2)

        if self.use_gru:
            h_next = self.gru(x, hidden_state)
        else:
            h_next = self.no_gru_proj(x)

        global_mean = h_next.mean(dim=0, keepdim=True).expand(num_nodes, -1)
        joint_repr = torch.cat([h_next, global_mean], dim=-1)

        phase_tensor = node_features[:, 10:].view(num_nodes, MAX_GREEN_PHASES, self.phase_feat_dim)
        phase_physics = phase_tensor[:, :, 0]

        node_ctx_expanded = joint_repr.unsqueeze(1).expand(-1, MAX_GREEN_PHASES, -1)
        scorer_in = torch.cat([node_ctx_expanded, phase_tensor], dim=-1)
        raw_score = self.phase_scorer(scorer_in).squeeze(-1)

        if self.use_prior:
            neural_delta = self.residual_bound * torch.tanh(raw_score)
            if isinstance(residual_scale, torch.Tensor):
                scale = residual_scale.to(device=neural_delta.device, dtype=neural_delta.dtype)
                if scale.dim() == 1:
                    scale = scale.unsqueeze(-1)
                neural_delta = neural_delta * scale
            elif residual_scale != 1.0:
                neural_delta = neural_delta * float(residual_scale)
            raw_logits = self.physics_scale * phase_physics + neural_delta
        else:
            neural_delta = raw_score
            raw_logits = raw_score

        valid_mask = action_mask.bool()
        empty_rows = ~valid_mask.any(dim=-1, keepdim=True)
        if empty_rows.any():
            valid_mask = valid_mask.clone()
            valid_mask[:, 0] = valid_mask[:, 0] | empty_rows.squeeze(-1)
        masked_logits = raw_logits.masked_fill(~valid_mask, -1e9)

        future_queue_pred = self.forecast_head(h_next).squeeze(-1)
        node_values = self.critic_head(joint_repr).squeeze(-1)

        if return_delta:
            return masked_logits, node_values, future_queue_pred, h_next, neural_delta
        return masked_logits, node_values, future_queue_pred, h_next

    def get_action_and_value(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        action_mask: torch.Tensor,
        hidden_state: torch.Tensor = None,
        action: torch.Tensor = None,
    ):
        logits, node_values, future_pred, h_next, neural_delta = self.forward(
            node_features, edge_index, edge_attr, action_mask, hidden_state, return_delta=True
        )
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()

        node_log_prob = dist.log_prob(action)
        node_entropy = dist.entropy()
        return action, node_log_prob, node_entropy, node_values, future_pred, h_next, neural_delta