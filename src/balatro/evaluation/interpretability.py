"""SHAP and LIME integration for decision interpretability.

Provides ``DecisionExplainer`` which produces human-readable feature
attributions for agent decisions.  Falls back gracefully when ``shap``
or ``lime`` packages are not installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.evaluation._feature_names import build_feature_names

_SHAP_AVAILABLE = True
try:
    import shap  # type: ignore[import-untyped]
except ImportError:
    _SHAP_AVAILABLE = False

_LIME_AVAILABLE = True
try:
    from lime.lime_tabular import LimeTabularExplainer  # type: ignore[import-untyped]
except ImportError:
    _LIME_AVAILABLE = False


class DecisionExplainer:
    """Explains agent decisions using SHAP or LIME.

    Parameters
    ----------
    network:
        The trained ``BalatroActorCritic`` network.
    obs_dim:
        Dimensionality of the flattened observation vector.  If not
        provided, feature names are generated with generic labels.
    """

    def __init__(
        self,
        network: BalatroActorCritic,
        obs_dim: int | None = None,
    ) -> None:
        self.network = network
        self.network.eval()
        self._feature_names = build_feature_names(obs_dim)

    @property
    def shap_available(self) -> bool:
        """Whether the ``shap`` package is importable."""
        return _SHAP_AVAILABLE

    @property
    def lime_available(self) -> bool:
        """Whether the ``lime`` package is importable."""
        return _LIME_AVAILABLE

    def explain_action(
        self,
        observation: np.ndarray,
        action_taken: int,
        *,
        n_background: int = 100,
        background_data: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Generate a SHAP explanation for a specific decision.

        Parameters
        ----------
        observation:
            Flattened observation vector ``(obs_dim,)``.
        action_taken:
            The discrete action index chosen by the agent.
        n_background:
            Number of synthetic background samples when
            *background_data* is not provided.
        background_data:
            Optional explicit background dataset ``(N, obs_dim)``.

        Returns
        -------
        Dictionary with keys ``"feature_attributions"`` (name → value),
        ``"action"`` (int), and ``"method"`` ("shap").

        Raises
        ------
        RuntimeError
            If ``shap`` is not installed.
        """
        if not _SHAP_AVAILABLE:
            raise RuntimeError(
                "shap package is not installed. "
                "Install with: pip install shap",
            )

        obs_dim = observation.shape[0]
        if background_data is None:
            background_data = np.random.randn(
                n_background, obs_dim,
            ).astype(np.float32)

        def _predict(x: np.ndarray) -> np.ndarray:
            t = torch.as_tensor(x, dtype=torch.float32)
            with torch.no_grad():
                logits, _ = self.network(t)
            return logits.numpy()

        explainer = shap.KernelExplainer(_predict, background_data[:50])
        shap_values = explainer.shap_values(
            observation.reshape(1, -1), nsamples=100,
        )

        if isinstance(shap_values, list):
            if action_taken < len(shap_values):
                values = shap_values[action_taken][0]
            else:
                values = shap_values[0][0]
        else:
            values = shap_values[0]

        attributions = self._map_attributions(values)
        return {
            "feature_attributions": attributions,
            "action": action_taken,
            "method": "shap",
        }

    def explain_with_lime(
        self,
        observation: np.ndarray,
        action_taken: int,
        *,
        num_features: int = 10,
        num_samples: int = 500,
    ) -> dict[str, Any]:
        """Generate a LIME explanation for a specific decision.

        Parameters
        ----------
        observation:
            Flattened observation vector ``(obs_dim,)``.
        action_taken:
            The discrete action index chosen by the agent.
        num_features:
            Number of top features to include.
        num_samples:
            Number of perturbed samples for the local model.

        Returns
        -------
        Dictionary with keys ``"feature_attributions"`` (name → value),
        ``"action"`` (int), and ``"method"`` ("lime").

        Raises
        ------
        RuntimeError
            If ``lime`` is not installed.
        """
        if not _LIME_AVAILABLE:
            raise RuntimeError(
                "lime package is not installed. "
                "Install with: pip install lime",
            )

        obs_dim = observation.shape[0]
        names = self._feature_names[:obs_dim]

        explainer = LimeTabularExplainer(
            training_data=np.random.randn(200, obs_dim).astype(np.float32),
            feature_names=names,
            mode="classification",
            discretize_continuous=False,
        )

        def _predict_proba(x: np.ndarray) -> np.ndarray:
            t = torch.as_tensor(x, dtype=torch.float32)
            with torch.no_grad():
                logits, _ = self.network(t)
                probs = torch.softmax(logits, dim=-1)
            return probs.numpy()

        explanation = explainer.explain_instance(
            observation,
            _predict_proba,
            labels=(action_taken,),
            num_features=num_features,
            num_samples=num_samples,
        )

        feature_weights = explanation.as_list(label=action_taken)
        attributions = {name: weight for name, weight in feature_weights}

        return {
            "feature_attributions": attributions,
            "action": action_taken,
            "method": "lime",
        }

    def _map_attributions(
        self,
        values: np.ndarray,
    ) -> dict[str, float]:
        """Map raw attribution values to human-readable feature names."""
        names = self._feature_names
        out: dict[str, float] = {}
        for i, val in enumerate(values):
            name = names[i] if i < len(names) else f"feature_{i}"
            out[name] = float(val)
        return out
