"""Observation flattening, normalization, and environment wrappers.

Provides ``FlattenObservation``, a Gymnasium wrapper that converts the
structured ``Dict`` observation space produced by ``BalatroEnv`` into a
single flat ``numpy`` vector suitable for neural-network input.

The wrapper pre-allocates a single flat buffer at initialisation and
writes sub-observations into fixed slices on each step, avoiding any
per-step ``np.concatenate`` allocation.  See AUDIT_REMEDIATION_GUIDE.md
§ "Memory Allocation in Reinforcement Learning Rollouts".
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FlattenObservation(gym.ObservationWrapper):  # type: ignore[misc]
    """Flatten a Dict observation space into a single Box vector.

    Each sub-observation is cast to ``float32`` and written into a
    pre-allocated buffer at a fixed offset (alphabetical key order).
    The resulting space is a ``Box`` with shape ``(total_flat_size,)``
    bounded in ``[0, inf]``.

    The buffer is allocated once in ``__init__`` and reused for every
    ``observation()`` call.  Callers that need to retain observations
    across steps should copy the returned array explicitly.
    """

    def __init__(self, env: gym.Env) -> None:  # type: ignore[type-arg]
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)

        self._keys: list[str] = sorted(env.observation_space.spaces.keys())

        self._offsets: list[int] = []
        self._lengths: list[int] = []
        offset = 0
        for key in self._keys:
            sub = env.observation_space[key]
            if isinstance(sub, spaces.MultiBinary):
                n = int(np.prod(sub.n))  # type: ignore[arg-type]
            else:
                n = int(np.prod(sub.shape))
            self._offsets.append(offset)
            self._lengths.append(n)
            offset += n

        self._flat_size = offset
        self._buffer = np.zeros(offset, dtype=np.float32)

        self.observation_space = spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(offset,),
            dtype=np.float32,
        )

    def observation(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Flatten the dict observation into the pre-allocated buffer."""
        for i, key in enumerate(self._keys):
            start = self._offsets[i]
            length = self._lengths[i]
            self._buffer[start : start + length] = (
                observation[key].astype(np.float32, copy=False).ravel()
            )
        return self._buffer
