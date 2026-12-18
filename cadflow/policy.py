import torch
from torch import nn

from cadflow.env import ACTION_HEAD_SIZES, GRID_SIZE, OBS_CHANNEL_COUNT, OBS_SCALAR_COUNT


OP_HEAD_IDX, SHAPE_HEAD_IDX, AXIS_HEAD_IDX = 0, 1, 2
INTERVAL_HEAD_START = 3


class CadPolicy(nn.Module):
    """Drawing encoder plus op -> shape -> axis -> intervals heads; reward weights enter as inputs."""

    def __init__(self, hidden_size=256, conv_channels=64):
        super().__init__()
        downsampled_size = GRID_SIZE // 4
        self.encoder = nn.Sequential(
            nn.Conv2d(OBS_CHANNEL_COUNT, conv_channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(conv_channels // 2, conv_channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(conv_channels, conv_channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(conv_channels * downsampled_size * downsampled_size, hidden_size),
            nn.GELU(),
        )
        self.trunk = nn.Sequential(nn.Linear(hidden_size + OBS_SCALAR_COUNT, hidden_size), nn.GELU())
        self.op_head = nn.Linear(hidden_size, ACTION_HEAD_SIZES[OP_HEAD_IDX])
        self.op_embedding = nn.Embedding(ACTION_HEAD_SIZES[OP_HEAD_IDX], hidden_size)
        self.shape_head = nn.Linear(hidden_size, ACTION_HEAD_SIZES[SHAPE_HEAD_IDX])
        self.shape_embedding = nn.Embedding(ACTION_HEAD_SIZES[SHAPE_HEAD_IDX], hidden_size)
        self.axis_head = nn.Linear(hidden_size, ACTION_HEAD_SIZES[AXIS_HEAD_IDX])
        self.axis_embedding = nn.Embedding(ACTION_HEAD_SIZES[AXIS_HEAD_IDX], hidden_size)
        self.interval_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, sum(ACTION_HEAD_SIZES[INTERVAL_HEAD_START:])),
        )
        self.value_head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, 1))

    def encode(self, obs_views, obs_scalars):
        features = self.encoder(obs_views.float())
        return self.trunk(torch.cat([features, obs_scalars], dim=-1))

    def _distributions_and_actions(self, hidden, actions, greedy):
        # chosen earlier heads condition later ones; given actions are teacher-forced
        distributions = []
        chosen = []
        context = hidden
        heads = (
            (self.op_head, self.op_embedding),
            (self.shape_head, self.shape_embedding),
            (self.axis_head, self.axis_embedding),
        )
        for head_idx, (head, embedding) in enumerate(heads):
            distribution = torch.distributions.Categorical(logits=head(context))
            choice = actions[:, head_idx] if actions is not None else self._pick(distribution, greedy)
            distributions.append(distribution)
            chosen.append(choice)
            context = context + embedding(choice)
        interval_logits = self.interval_head(context).split(list(ACTION_HEAD_SIZES[INTERVAL_HEAD_START:]), dim=-1)
        for offset, logits in enumerate(interval_logits):
            distribution = torch.distributions.Categorical(logits=logits)
            head_idx = INTERVAL_HEAD_START + offset
            chosen.append(actions[:, head_idx] if actions is not None else self._pick(distribution, greedy))
            distributions.append(distribution)
        return distributions, torch.stack(chosen, dim=-1)

    @staticmethod
    def _pick(distribution, greedy):
        return distribution.probs.argmax(dim=-1) if greedy else distribution.sample()

    def forward(self, obs_views, obs_scalars, actions=None, greedy=False):
        hidden = self.encode(obs_views, obs_scalars)
        distributions, chosen = self._distributions_and_actions(hidden, actions, greedy)
        head_log_probs = torch.stack([dist.log_prob(chosen[:, idx]) for idx, dist in enumerate(distributions)], -1)
        entropy = torch.stack([dist.entropy() for dist in distributions], -1).sum(-1)
        value = self.value_head(hidden).squeeze(-1)
        return chosen, head_log_probs, entropy, value
