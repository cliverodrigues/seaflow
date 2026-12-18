import torch
from torch import nn

from seaflow.env import (
    ACTION_COUNT,
    EGO_FEATURE_COUNT,
    ISLAND_FEATURE_COUNT,
    ISLAND_SLOT_COUNT,
    PARTNER_FEATURE_COUNT,
    PARTNER_SLOT_COUNT,
)


MASKED_POOL_VALUE = -1e9


def mlp(in_features, hidden_size, out_features):
    return nn.Sequential(nn.Linear(in_features, hidden_size), nn.GELU(), nn.Linear(hidden_size, out_features))


class SlotEncoder(nn.Module):
    """GigaFlow-style set encoder: shared per-entity MLPs, masked max-pool, then a trunk."""

    def __init__(self, hidden_size):
        super().__init__()
        self.ego_encoder = mlp(EGO_FEATURE_COUNT, hidden_size, hidden_size)
        self.partner_encoder = mlp(PARTNER_FEATURE_COUNT, hidden_size, hidden_size)
        self.island_encoder = mlp(ISLAND_FEATURE_COUNT, hidden_size, hidden_size)
        self.trunk = nn.Sequential(nn.GELU(), nn.Linear(3 * hidden_size, hidden_size), nn.GELU())

    @staticmethod
    def _encode_slots(slots, encoder):
        # feature 0 is the slot's valid flag; an all-empty set pools to zeros
        embeddings = encoder(slots)
        valid = slots[..., :1] > 0.5
        pooled = embeddings.masked_fill(~valid, MASKED_POOL_VALUE).max(dim=-2).values
        return torch.where(valid.any(dim=-2), pooled, torch.zeros_like(pooled))

    def forward(self, observations):
        partner_end = EGO_FEATURE_COUNT + PARTNER_SLOT_COUNT * PARTNER_FEATURE_COUNT
        ego = observations[:, :EGO_FEATURE_COUNT]
        partners = observations[:, EGO_FEATURE_COUNT:partner_end].reshape(-1, PARTNER_SLOT_COUNT, PARTNER_FEATURE_COUNT)
        islands = observations[:, partner_end:].reshape(-1, ISLAND_SLOT_COUNT, ISLAND_FEATURE_COUNT)
        features = [
            self.ego_encoder(ego),
            self._encode_slots(partners, self.partner_encoder),
            self._encode_slots(islands, self.island_encoder),
        ]
        return self.trunk(torch.cat(features, dim=-1))


class SeaPolicy(nn.Module):
    """Separate actor and critic encoders: contact penalties make value gradients dwarf the policy gradient."""

    def __init__(self, hidden_size=128):
        super().__init__()
        self.actor_encoder = SlotEncoder(hidden_size)
        self.critic_encoder = SlotEncoder(hidden_size)
        self.actor = mlp(hidden_size, hidden_size, ACTION_COUNT)
        self.critic = mlp(hidden_size, hidden_size, 1)

    def forward(self, observations):
        logits = self.actor(self.actor_encoder(observations))
        return logits, self.critic(self.critic_encoder(observations)).squeeze(-1)

    def act(self, observations, greedy=False):
        logits, value = self(observations)
        distribution = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(dim=-1) if greedy else distribution.sample()
        return action, distribution.log_prob(action), distribution.entropy(), value

    def evaluate_actions(self, observations, actions):
        logits, value = self(observations)
        distribution = torch.distributions.Categorical(logits=logits)
        return distribution.log_prob(actions), distribution.entropy(), value
