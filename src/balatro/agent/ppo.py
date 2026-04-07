"""Proximal Policy Optimization with phase-aware head routing.

Implements PPO-Clip with clipped surrogate objective, GAE, value
function clipping, entropy bonus, gradient clipping, and cosine LR
annealing.  Each transition is routed to the correct policy/value
head pair (tactical vs strategic) based on the game phase at
collection time.

HAND-phase transitions use a **DouZero-style Q-value evaluator**
(``TacticalQNetwork``) that scores all legal card combinations.
Strategic transitions continue to use the flat 496-action Categorical.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro.agent.buffers import CounterfactualBuffer, RolloutBuffer
from balatro.agent.networks import (
    PHASE_STRATEGIC,
    PHASE_TACTICAL,
    BalatroActorCritic,
    TacticalQNetwork,
)
from balatro.agent.tactical_agent import _enumerate_legal_hand_actions
from balatro.env.action_space import (
    DISCARD_OFFSET,
    PLAY_OFFSET,
    decode_action,
    factored_to_flat_index,
)
from balatro.engine.scoring import score_hand_hypothetical
from balatro.env.action_space import _COMBO_LIST
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

_TACTICAL_PHASES = frozenset({"hand"})
_STRATEGIC_PHASES = frozenset({"blind_select", "shop", "pack_open"})

_LOGIT_CLAMP = 5.0
_RATIO_MIN = 0.01
_RATIO_MAX = 100.0
_SCORE_NORM = 300.0
_MAX_COUNTERFACTUALS = 10


class PPOTrainer:
    """PPO training loop with phase-aware head routing."""

    def __init__(
        self,
        env: BalatroEnv | FlattenObservation,
        network: BalatroActorCritic,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coeff: float = 0.05,
        entropy_floor: float = 0.1,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 64,
        n_steps: int = 2048,
        total_timesteps: int = 10_000_000,
        q_network: TacticalQNetwork | None = None,
        temperature: float = 1.0,
        use_scoring: bool = False,
    ) -> None:
        self.env = env
        self.network = network
        self.optimizer = torch.optim.Adam(
            network.parameters(), lr=lr,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(total_timesteps // n_steps, 1),
        )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coeff = entropy_coeff
        self.entropy_floor = entropy_floor
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.n_steps = n_steps
        self._obs_dim = int(np.prod(env.observation_space.shape))
        self._action_dim = int(env.action_space.n)
        self.temperature = temperature

        self.q_network = q_network
        self.q_optimizer: torch.optim.Adam | None = None
        if q_network is not None:
            self.q_optimizer = torch.optim.Adam(
                q_network.parameters(), lr=lr,
            )
        self.counterfactual_buffer = CounterfactualBuffer()
        self.use_scoring = use_scoring

    @staticmethod
    def _phase_indicator(info: dict[str, Any]) -> int:
        """Map the env game_phase string to a head-routing int."""
        gp = info.get("game_phase", "hand")
        if gp in _TACTICAL_PHASES:
            return PHASE_TACTICAL
        if gp in _STRATEGIC_PHASES:
            return PHASE_STRATEGIC
        return PHASE_TACTICAL

    @staticmethod
    def _phase_str(phase_int: int) -> str:
        """Convert a phase int to the string expected by forward()."""
        return "strategic" if phase_int == PHASE_STRATEGIC else "tactical"

    def _flatten_obs(self, obs: Any) -> np.ndarray:
        """Flatten a dict observation to a float32 vector."""
        if isinstance(obs, dict):
            return np.concatenate(
                [obs[k].astype(np.float32).ravel()
                 for k in sorted(obs.keys())],
            )
        return obs

    def _sample_q_tactical(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[int, float, float, np.ndarray, int]:
        """Sample a tactical action via Q-value combination evaluation.

        Returns ``(flat_action, log_prob, value, combo_vec, mode)``.
        """
        assert self.q_network is not None

        legal = _enumerate_legal_hand_actions(action_mask)
        if not legal:
            val = self._get_tactical_value(obs)
            return int(np.argmax(action_mask)), 0.0, val, np.zeros(8, dtype=np.float32), 0

        flat_indices = [t[0] for t in legal]
        combos = np.array([t[1] for t in legal], dtype=np.float32)
        modes_arr = np.array([t[2] for t in legal], dtype=np.float32)

        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        combos_t = torch.as_tensor(combos)
        modes_t = torch.as_tensor(modes_arr).unsqueeze(-1)

        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network.evaluate_combinations(
                obs_t, combos_t, modes_t,
            )

        if self.temperature == 0.0:
            sel_idx = int(q_values.argmax().item())
            log_prob = 0.0
        else:
            scaled = q_values / self.temperature
            log_probs_t = scaled - scaled.logsumexp(dim=0)
            dist = torch.distributions.Categorical(logits=scaled)
            sel_idx = int(dist.sample().item())
            log_prob = float(log_probs_t[sel_idx].item())

        val = self._get_tactical_value(obs)

        return (
            flat_indices[sel_idx],
            log_prob,
            val,
            combos[sel_idx].copy(),
            int(modes_arr[sel_idx]),
        )

    def _get_tactical_value(self, obs: np.ndarray) -> float:
        """Get the tactical value estimate from the actor-critic."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _, _, value = self.network.forward_factored_tactical(obs_t)
        return float(value.item())

    def _sample_scored_tactical(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[int, float, float, np.ndarray, int]:
        """Two-stage tactical selection: policy picks play/discard, scorer picks cards.

        Stage 1: The policy network's mode head decides play vs discard.
        Stage 2: If play, the deterministic scorer picks the best combo.
                 If discard, the policy's card head picks which cards.

        Returns ``(flat_action, log_prob, value, combo_vec, mode)``.
        """
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32,
        ).unsqueeze(0)
        card_logits, mode_logits, value = (
            self.network.forward_factored_tactical(obs_t)
        )
        card_logits = card_logits.squeeze(0).clamp(
            -_LOGIT_CLAMP, _LOGIT_CLAMP,
        )
        mode_logits = mode_logits.squeeze(0)
        val = float(value.item())

        card_valid = torch.as_tensor(
            action_mask[PLAY_OFFSET:PLAY_OFFSET + 8],
            dtype=torch.float32,
        )
        discard_ok = float(
            action_mask[DISCARD_OFFSET:DISCARD_OFFSET + 218].any(),
        )
        mode_valid = torch.tensor([1.0, discard_ok])

        card_logits = card_logits.masked_fill(card_valid == 0, -1e8)
        mode_logits = mode_logits.masked_fill(
            mode_valid == 0, float("-inf"),
        )

        card_dist = torch.distributions.Bernoulli(logits=card_logits)
        mode_dist = torch.distributions.Categorical(logits=mode_logits)
        mode_t = mode_dist.sample()
        mode_int = int(mode_t.item())
        mode_lp = mode_dist.log_prob(mode_t)

        if mode_int == 1:
            card_mask_t = card_dist.sample() * card_valid
            n_sel = card_mask_t.sum().int().item()
            if n_sel == 0:
                masked = card_logits.clone()
                masked[card_valid == 0] = float("-inf")
                card_mask_t = torch.zeros_like(card_mask_t)
                card_mask_t[masked.argmax()] = 1.0
            elif n_sel > 5:
                idx = card_mask_t.nonzero(as_tuple=True)[0]
                _, keep = card_logits[idx].topk(5)
                new_mask = torch.zeros_like(card_mask_t)
                new_mask[idx[keep]] = 1.0
                card_mask_t = new_mask
            card_lp = card_dist.log_prob(card_mask_t).sum()
            lp = float((mode_lp + card_lp).item())
            flat_idx = factored_to_flat_index(
                card_mask_t.int().tolist(), 1,
            )
            return flat_idx, lp, val, card_mask_t.numpy(), 1

        inner_env: BalatroEnv = self.env.unwrapped  # type: ignore[assignment]
        assert inner_env.game is not None
        state = inner_env.game.state_manager.state
        hand = list(state.hand)
        hand_levels = state.hand_levels

        best_flat = -1
        best_score = -1.0
        best_combo = np.zeros(8, dtype=np.float32)

        for rel in range(min(218, len(_COMBO_LIST))):
            flat = PLAY_OFFSET + rel
            if not action_mask[flat]:
                continue
            combo = _COMBO_LIST[rel]
            cards = [hand[i] for i in combo if i < len(hand)]
            if not cards:
                continue
            score = float(score_hand_hypothetical(cards, hand_levels))
            if score > best_score:
                best_score = score
                best_flat = flat
                best_combo = np.zeros(8, dtype=np.float32)
                for idx in combo:
                    best_combo[idx] = 1.0

        if best_flat < 0:
            legal = np.nonzero(action_mask)[0]
            best_flat = int(legal[0]) if len(legal) > 0 else 0

        best_combo_t = torch.as_tensor(best_combo, dtype=torch.float32)
        card_lp = card_dist.log_prob(best_combo_t).sum()
        lp = float((mode_lp + card_lp).item())

        return best_flat, lp, val, best_combo, 0

    def _generate_counterfactuals(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        played_flat: int,
    ) -> None:
        """Score alternative legal combinations and store as Q-targets.

        Samples up to ``_MAX_COUNTERFACTUALS`` legal play actions
        (excluding the one actually played), evaluates their
        hypothetical score using the engine's hand evaluator, and
        adds them to ``self.counterfactual_buffer``.
        """
        inner_env: BalatroEnv = self.env.unwrapped  # type: ignore[assignment]
        if inner_env.game is None:
            return
        state = inner_env.game.state_manager.state
        hand = list(state.hand)
        hand_levels = state.hand_levels
        if not hand:
            return

        play_actions: list[tuple[int, np.ndarray, int]] = []
        for rel in range(min(218, len(_COMBO_LIST))):
            flat = PLAY_OFFSET + rel
            if flat == played_flat:
                continue
            if not action_mask[flat]:
                continue
            combo = _COMBO_LIST[rel]
            vec = np.zeros(8, dtype=np.float32)
            for idx in combo:
                vec[idx] = 1.0
            play_actions.append((flat, vec, 0))

        if not play_actions:
            return

        rng = np.random.default_rng()
        n_sample = min(_MAX_COUNTERFACTUALS, len(play_actions))
        chosen_indices = rng.choice(
            len(play_actions), size=n_sample, replace=False,
        )

        for ci in chosen_indices:
            _, combo_vec, mode = play_actions[ci]
            card_indices = [i for i in range(8) if combo_vec[i] > 0.5]
            cards = [hand[i] for i in card_indices if i < len(hand)]
            if not cards:
                continue
            hyp_score = score_hand_hypothetical(cards, hand_levels)
            q_target = min(float(hyp_score) / _SCORE_NORM, 1.0)
            self.counterfactual_buffer.add(
                obs=obs, combo_vector=combo_vec,
                mode=mode, q_target=q_target,
            )

    def _sample_factored_tactical(
        self,
        obs_t: torch.Tensor,
        action_mask: np.ndarray,
    ) -> tuple[int, float, float, np.ndarray, int]:
        """Sample a factored tactical action from the card/mode heads.

        Returns ``(flat_action, log_prob, value, card_mask_np, mode)``.
        """
        card_logits, mode_logits, value = (
            self.network.forward_factored_tactical(obs_t)
        )
        card_logits = card_logits.squeeze(0)
        mode_logits = mode_logits.squeeze(0)

        card_valid = torch.as_tensor(
            action_mask[PLAY_OFFSET:PLAY_OFFSET + 8],
            dtype=torch.float32,
        )
        discard_ok = float(
            action_mask[DISCARD_OFFSET:DISCARD_OFFSET + 218].any(),
        )
        mode_valid = torch.tensor([1.0, discard_ok])

        card_logits = card_logits.clamp(-_LOGIT_CLAMP, _LOGIT_CLAMP)
        card_logits = card_logits.masked_fill(card_valid == 0, -1e8)
        mode_logits = mode_logits.masked_fill(mode_valid == 0, float("-inf"))

        card_dist = torch.distributions.Bernoulli(logits=card_logits)
        mode_dist = torch.distributions.Categorical(logits=mode_logits)

        card_mask_t = card_dist.sample() * card_valid
        mode_t = mode_dist.sample()

        n_sel = card_mask_t.sum().int().item()
        if n_sel == 0:
            masked = card_logits.clone()
            masked[card_valid == 0] = float("-inf")
            card_mask_t = torch.zeros_like(card_mask_t)
            card_mask_t[masked.argmax()] = 1.0
        elif n_sel > 5:
            idx = card_mask_t.nonzero(as_tuple=True)[0]
            _, keep = card_logits[idx].topk(5)
            new_mask = torch.zeros_like(card_mask_t)
            new_mask[idx[keep]] = 1.0
            card_mask_t = new_mask

        card_lp = card_dist.log_prob(card_mask_t).sum()
        mode_lp = mode_dist.log_prob(mode_t)
        log_prob = (card_lp + mode_lp).item()

        card_list = card_mask_t.int().tolist()
        mode_int = int(mode_t.item())
        flat_idx = factored_to_flat_index(card_list, mode_int)
        card_np = card_mask_t.numpy()

        return flat_idx, log_prob, float(value.item()), card_np, mode_int

    def collect_rollout(self) -> RolloutBuffer:
        """Collect ``n_steps`` transitions with phase tracking.

        Tactical (HAND) transitions use either the Q-network evaluator
        (if available) or the factored card/mode heads as fallback.
        Strategic transitions use the flat 496-action Categorical.
        """
        buffer = RolloutBuffer(
            n_steps=self.n_steps,
            obs_dim=self._obs_dim,
            action_dim=self._action_dim,
        )
        self.counterfactual_buffer.reset()
        obs, info = self.env.reset()
        obs = self._flatten_obs(obs)

        for _ in range(self.n_steps):
            action_mask = info.get(
                "action_mask",
                np.ones(self._action_dim, dtype=np.float32),
            )
            pi = self._phase_indicator(info)

            obs_t = torch.as_tensor(
                obs, dtype=torch.float32,
            ).unsqueeze(0)

            card_mask_np: np.ndarray | None = None
            combo_vec_np: np.ndarray | None = None
            mode_int = 0

            with torch.no_grad():
                if pi == PHASE_TACTICAL:
                    if self.use_scoring:
                        action_int, lp, val, combo_vec_np, mode_int = (
                            self._sample_scored_tactical(obs, action_mask)
                        )
                        card_mask_np = combo_vec_np
                    elif self.q_network is not None:
                        action_int, lp, val, combo_vec_np, mode_int = (
                            self._sample_q_tactical(obs, action_mask)
                        )
                        card_mask_np = combo_vec_np
                    else:
                        action_int, lp, val, card_mask_np, mode_int = (
                            self._sample_factored_tactical(obs_t, action_mask)
                        )
                else:
                    mask_t = torch.as_tensor(
                        action_mask, dtype=torch.float32,
                    ).unsqueeze(0)
                    logits, value = self.network(
                        obs_t, mask_t, phase="strategic",
                    )
                    dist = torch.distributions.Categorical(
                        logits=logits,
                    )
                    action = dist.sample()
                    lp = float(dist.log_prob(action).item())
                    val = float(value.item())
                    action_int = int(action.item())

            next_obs, reward, terminated, truncated, info = (
                self.env.step(action_int)
            )
            done = terminated or truncated
            next_obs = self._flatten_obs(next_obs)

            sc = float(info.get("score_change", 0.0))
            won = bool(info.get("won", False))

            buffer.add(
                obs=obs,
                action=action_int,
                reward=float(reward),
                value=val,
                log_prob=lp,
                done=done,
                action_mask=action_mask.astype(np.float32),
                phase=pi,
                card_mask=card_mask_np,
                mode=mode_int,
                combo_vector=combo_vec_np,
                score_change=sc if pi == PHASE_TACTICAL else 0.0,
                won=won,
            )

            if (
                pi == PHASE_TACTICAL
                and (self.q_network is not None or self.use_scoring)
                and not done
            ):
                self._generate_counterfactuals(
                    obs, action_mask, action_int,
                )

            if done:
                obs, info = self.env.reset()
                obs = self._flatten_obs(obs)
            else:
                obs = next_obs

        with torch.no_grad():
            ps = self._phase_str(self._phase_indicator(info))
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32,
            ).unsqueeze(0)
            _, last_value = self.network(obs_t, phase=ps)
            buffer.compute_returns_and_advantages(
                last_value=float(last_value.item()),
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )

        if self.q_network is not None:
            norm_scores = np.minimum(
                buffer.score_changes / _SCORE_NORM, 1.0,
            )
            future = self.gamma * buffer.returns
            buffer.q_targets[:] = norm_scores + future

        return buffer

    def _compute_factored_logprob_and_entropy(
        self,
        obs: torch.Tensor,
        card_masks: torch.Tensor,
        modes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute factored log-prob, entropy, and values for tactical steps.

        Returns ``(log_probs, entropies, values)`` — all shape ``(B,)``.
        """
        card_logits, mode_logits, values = (
            self.network.forward_factored_tactical(obs)
        )
        card_logits = card_logits.clamp(-_LOGIT_CLAMP, _LOGIT_CLAMP)
        card_dist = torch.distributions.Bernoulli(logits=card_logits)
        mode_dist = torch.distributions.Categorical(logits=mode_logits)

        card_lp = card_dist.log_prob(card_masks).sum(dim=-1)
        mode_lp = mode_dist.log_prob(modes)

        log_probs = card_lp + mode_lp
        entropies = (
            card_dist.entropy().sum(dim=-1) + mode_dist.entropy()
        )
        return log_probs, entropies, values

    def update(
        self, buffer: RolloutBuffer,
    ) -> dict[str, float]:
        """Run ``n_epochs`` of PPO updates on the rollout.

        Tactical steps are trained via Q-network MSE loss when a
        ``TacticalQNetwork`` is available; otherwise the factored
        Bernoulli path is used.  Strategic steps always use the flat
        Categorical.
        """
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_q_loss = 0.0
        n_updates = 0

        use_q = self.q_network is not None
        use_deterministic_tactical = use_q

        for _ in range(self.n_epochs):
            for batch in buffer.minibatch_iterator(
                self.batch_size,
            ):
                obs = batch["obs"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                masks = batch["action_masks"]
                phases = batch["phases"]
                b_card_masks = batch["card_masks"]
                b_modes = batch["modes"]
                b_combos = batch["combo_vectors"]
                b_q_targets = batch["q_targets"]

                advantages = (
                    advantages - advantages.mean()
                ) / (advantages.std() + 1e-8)

                B = obs.shape[0]
                is_tactical = (phases == PHASE_TACTICAL)
                is_strategic = ~is_tactical
                has_tactical = is_tactical.any()
                has_strategic = is_strategic.any()

                new_log_probs = torch.zeros(B, device=obs.device)
                entropies = torch.zeros(B, device=obs.device)
                values = torch.zeros(B, device=obs.device)

                if has_strategic:
                    s_logits, s_vals = self.network(
                        obs[is_strategic],
                        masks[is_strategic],
                        phase="strategic",
                    )
                    s_dist = torch.distributions.Categorical(
                        logits=s_logits,
                    )
                    new_log_probs[is_strategic] = s_dist.log_prob(
                        actions[is_strategic],
                    )
                    entropies[is_strategic] = s_dist.entropy()
                    values[is_strategic] = s_vals

                if has_tactical:
                    if use_deterministic_tactical:
                        _, _, t_vals = (
                            self.network.forward_factored_tactical(
                                obs[is_tactical],
                            )
                        )
                        values[is_tactical] = t_vals
                        new_log_probs[is_tactical] = old_log_probs[is_tactical]
                        entropies[is_tactical] = self.temperature
                    else:
                        t_lp, t_ent, t_vals = (
                            self._compute_factored_logprob_and_entropy(
                                obs[is_tactical],
                                b_card_masks[is_tactical],
                                b_modes[is_tactical],
                            )
                        )
                        new_log_probs[is_tactical] = t_lp
                        entropies[is_tactical] = t_ent
                        values[is_tactical] = t_vals

                entropy = entropies.mean()

                ratio = torch.exp(
                    new_log_probs - old_log_probs,
                )
                ratio = ratio.clamp(_RATIO_MIN, _RATIO_MAX)
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.clip_ratio,
                        1.0 + self.clip_ratio,
                    )
                    * advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, returns)

                ent_coeff = self.entropy_coeff
                if entropy.item() < self.entropy_floor:
                    ent_coeff = ent_coeff * 2.0

                loss = (
                    policy_loss
                    + self.value_coeff * value_loss
                    - ent_coeff * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                q_loss_val = 0.0
                if use_q and has_tactical and self.q_optimizer is not None:
                    t_obs = obs[is_tactical]
                    t_combos = b_combos[is_tactical]
                    t_modes_f = b_modes[is_tactical].float().unsqueeze(-1)
                    t_targets = b_q_targets[is_tactical]

                    all_obs = [t_obs]
                    all_combos = [t_combos]
                    all_modes = [t_modes_f]
                    all_targets = [t_targets]

                    n_cf = len(self.counterfactual_buffer)
                    if n_cf > 0:
                        cf_obs, cf_c, cf_m, cf_t = (
                            self.counterfactual_buffer.as_tensors()
                        )
                        n_tac = int(t_obs.shape[0])
                        n_pick = min(n_tac, n_cf)
                        idx = torch.randperm(n_cf)[:n_pick]
                        all_obs.append(cf_obs[idx])
                        all_combos.append(cf_c[idx])
                        all_modes.append(cf_m[idx])
                        all_targets.append(cf_t[idx])

                    cat_obs = torch.cat(all_obs, dim=0)
                    cat_combos = torch.cat(all_combos, dim=0)
                    cat_modes = torch.cat(all_modes, dim=0)
                    cat_targets = torch.cat(all_targets, dim=0)

                    inp = torch.cat(
                        [cat_obs, cat_combos, cat_modes], dim=-1,
                    )
                    q_pred = self.q_network(inp)  # type: ignore[union-attr]
                    q_loss = F.mse_loss(q_pred, cat_targets)

                    self.q_optimizer.zero_grad()
                    q_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.q_network.parameters(),  # type: ignore[union-attr]
                        self.max_grad_norm,
                    )
                    self.q_optimizer.step()
                    q_loss_val = q_loss.item()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                total_q_loss += q_loss_val
                n_updates += 1

        self.scheduler.step()

        denom = max(n_updates, 1)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
            "q_loss": total_q_loss / denom,
            "learning_rate": self.scheduler.get_last_lr()[0],
        }

    def train(
        self, total_timesteps: int,
    ) -> list[dict[str, float]]:
        """Run the full training loop."""
        all_metrics: list[dict[str, float]] = []
        timesteps = 0
        while timesteps < total_timesteps:
            buffer = self.collect_rollout()
            metrics = self.update(buffer)
            metrics["timesteps"] = float(
                timesteps + self.n_steps,
            )
            all_metrics.append(metrics)
            timesteps += self.n_steps
        return all_metrics
