"""Neural network architectures for the Balatro agent.

Provides the ``BalatroActorCritic`` module — a configurable network
with **branched** policy and value heads for the Tactical (HAND) and
Strategic (SHOP / BLIND_SELECT / PACK_OPEN) phases.

Two backbone modes are available (selected via ``shared_backbone``):

* **Shared** (default) — a single backbone feeds all heads.  Simpler
  and backward compatible with all existing checkpoints.
* **Decoupled** — two independent backbones (``tactical_backbone``
  and ``strategic_backbone``), each ``hidden_dim // 2`` wide, so that
  hand-evaluation and economic-planning gradients never interfere.
  Total parameter count is roughly comparable to the shared mode.

Phase constants
---------------
``PHASE_TACTICAL`` (0) — HAND phase (card play / discard decisions).
``PHASE_STRATEGIC`` (1) — SHOP, BLIND_SELECT, PACK_OPEN phases.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PHASE_TACTICAL: int = 0
PHASE_STRATEGIC: int = 1


def _make_head(in_dim: int, out_dim: int) -> nn.Sequential:
    """Build a two-layer MLP head (Linear → ReLU → Linear)."""
    return nn.Sequential(
        nn.Linear(in_dim, in_dim),
        nn.ReLU(),
        nn.Linear(in_dim, out_dim),
    )


def _build_backbone(
    obs_dim: int, hidden_dim: int, n_layers: int,
) -> nn.Sequential:
    """Build a backbone of ``n_layers - 1`` blocks.

    Each block: ``Linear → LayerNorm → ReLU → Dropout(0.1)``.
    """
    layers: list[nn.Module] = []
    in_dim = obs_dim
    for _ in range(n_layers - 1):
        layers.extend([
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        ])
        in_dim = hidden_dim
    return nn.Sequential(*layers)


class BalatroActorCritic(nn.Module):
    """Backbone(s) with branched phase-specific heads.

    Parameters
    ----------
    obs_dim:
        Dimensionality of the flattened observation vector.
    action_dim:
        Number of discrete actions (496 for Balatro).
    hidden_dim:
        Width of hidden layers.  In shared mode this is the backbone
        width.  In decoupled mode each backbone is ``hidden_dim // 2``
        wide.
    n_layers:
        Total number of backbone blocks (the last block is the head input).
    shared_backbone:
        If ``True`` (default), a single backbone feeds all heads.
        If ``False``, two independent backbones are created.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        n_layers: int = 4,
        *,
        shared_backbone: bool = True,
    ) -> None:
        super().__init__()
        self._shared_backbone = shared_backbone

        if shared_backbone:
            self.backbone = _build_backbone(obs_dim, hidden_dim, n_layers)
            head_dim = hidden_dim
        else:
            decoupled_dim = hidden_dim // 2
            self.tactical_backbone = _build_backbone(
                obs_dim, decoupled_dim, n_layers,
            )
            self.strategic_backbone = _build_backbone(
                obs_dim, decoupled_dim, n_layers,
            )
            self.backbone = self.tactical_backbone
            head_dim = decoupled_dim

        self.tactical_policy_head = _make_head(head_dim, action_dim)
        self.tactical_value_head = _make_head(head_dim, 1)
        self.strategic_policy_head = _make_head(head_dim, action_dim)
        self.strategic_value_head = _make_head(head_dim, 1)

        self.tactical_card_head = _make_head(head_dim, 8)
        self.tactical_mode_head = _make_head(head_dim, 2)

        # Backward-compatible aliases used by external code that
        # accesses heads directly (e.g. interpretability explainers).
        self.policy_head = self.tactical_policy_head
        self.value_head = self.tactical_value_head

    # -------------------------------------------------------------------
    # Feature extraction helpers
    # -------------------------------------------------------------------

    def _tactical_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract features for tactical heads."""
        if self._shared_backbone:
            return self.backbone(obs)
        return self.tactical_backbone(obs)

    def _strategic_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract features for strategic heads."""
        if self._shared_backbone:
            return self.backbone(obs)
        return self.strategic_backbone(obs)

    # -------------------------------------------------------------------
    # Forward passes
    # -------------------------------------------------------------------

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        phase: str | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(logits, values)``.

        Parameters
        ----------
        obs:
            Batch of flattened observations ``(B, obs_dim)``.
        action_mask:
            Optional binary mask ``(B, action_dim)`` where 1 = legal.
            Illegal actions receive ``-inf`` logits.
        phase:
            Head selection.  Accepted values:

            * ``None`` — use tactical heads (backward compatible).
            * ``"tactical"`` — use tactical heads for the whole batch.
            * ``"strategic"`` — use strategic heads for the whole batch.
            * ``torch.Tensor`` of ``int64/int8`` with shape ``(B,)`` —
              per-element routing where 0 = tactical, 1 = strategic.

        Returns
        -------
        logits:
            Raw action logits ``(B, action_dim)``.
        values:
            State-value estimates ``(B,)``.
        """
        if phase is None or phase == "tactical":
            feat = self._tactical_features(obs)
            logits = self.tactical_policy_head(feat)
            value = self.tactical_value_head(feat)
        elif phase == "strategic":
            feat = self._strategic_features(obs)
            logits = self.strategic_policy_head(feat)
            value = self.strategic_value_head(feat)
        elif isinstance(phase, torch.Tensor):
            logits, value = self._mixed_phase_forward(obs, phase)
        else:
            raise ValueError(f"Unknown phase: {phase!r}")

        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float("-inf"))

        return logits, value.squeeze(-1)

    def forward_factored_tactical(
        self,
        obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning factored tactical outputs.

        Parameters
        ----------
        obs:
            Batch of flattened observations ``(B, obs_dim)``.

        Returns
        -------
        card_logits:
            Independent card-selection logits ``(B, 8)``.
        mode_logits:
            Play-vs-discard logits ``(B, 2)``.
        values:
            State-value estimates ``(B,)``.
        """
        feat = self._tactical_features(obs)
        card_logits = self.tactical_card_head(feat)
        mode_logits = self.tactical_mode_head(feat)
        value = self.tactical_value_head(feat)
        return card_logits, mode_logits, value.squeeze(-1)

    def _mixed_phase_forward(
        self,
        obs: torch.Tensor,
        phase: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route each batch element to the correct head pair.

        In shared mode the backbone runs once.  In decoupled mode both
        backbones run and results are selected per-element.
        """
        if self._shared_backbone:
            t_feat = s_feat = self.backbone(obs)
        else:
            t_feat = self.tactical_backbone(obs)
            s_feat = self.strategic_backbone(obs)

        t_logits = self.tactical_policy_head(t_feat)
        s_logits = self.strategic_policy_head(s_feat)
        t_value = self.tactical_value_head(t_feat)
        s_value = self.strategic_value_head(s_feat)

        is_strategic = (phase == PHASE_STRATEGIC).unsqueeze(-1)
        logits = torch.where(is_strategic, s_logits, t_logits)
        value = torch.where(is_strategic, s_value, t_value)

        return logits, value


_COMBO_ENCODING_DIM: int = 9


class TacticalQNetwork(nn.Module):
    """DouZero-style Q-value evaluator for card combinations.

    Instead of constructing a hand from independent Bernoulli slots,
    this network *evaluates* pre-enumerated legal combinations.  The
    agent picks the highest-scoring one.

    Parameters
    ----------
    obs_dim:
        Dimensionality of the flattened observation vector.
    hidden_dim:
        Width of the two hidden layers.
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self._obs_dim = obs_dim

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.combo_encoder = nn.Sequential(
            nn.Linear(_COMBO_ENCODING_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.merge_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs_combo: torch.Tensor) -> torch.Tensor:
        """Return Q-values for ``(obs, combination)`` pairs.

        Parameters
        ----------
        obs_combo:
            Concatenated observation + combination encoding,
            shape ``(B, obs_dim + 9)``.

        Returns
        -------
        Q-values of shape ``(B,)``.
        """
        obs = obs_combo[:, : self._obs_dim]
        combo = obs_combo[:, self._obs_dim :]

        obs_embed = self.obs_encoder(obs)
        combo_embed = self.combo_encoder(combo)
        merged = obs_embed * combo_embed
        return self.merge_head(merged).squeeze(-1)

    def evaluate_combinations(
        self,
        obs: torch.Tensor,
        combinations: torch.Tensor,
        modes: torch.Tensor,
    ) -> torch.Tensor:
        """Score all legal combinations for a single observation.

        Parameters
        ----------
        obs:
            Single observation vector, shape ``(obs_dim,)``.
        combinations:
            Binary card-selection masks, shape ``(N, 8)``.
        modes:
            Play/discard flags, shape ``(N, 1)`` or ``(N,)``.

        Returns
        -------
        Q-values of shape ``(N,)``.
        """
        n = combinations.shape[0]
        obs_expanded = obs.unsqueeze(0).expand(n, -1)
        if modes.dim() == 1:
            modes = modes.unsqueeze(-1)
        inp = torch.cat([obs_expanded, combinations, modes.float()], dim=-1)
        return self.forward(inp)
