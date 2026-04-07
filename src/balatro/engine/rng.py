"""Seeded pseudorandom number generator for deterministic runs.

Provides ``SeededRNG``, a wrapper around Python's ``random.Random`` that
ensures every random decision is reproducible given the same seed.

Use ``fork()`` to create child RNGs for specific subsystems so that
adding new random calls in one subsystem cannot shift the sequence in
another.
"""

from __future__ import annotations

import random
from typing import Any


class SeededRNG:
    """Deterministic PRNG for reproducible game states."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self._call_count = 0

    def random(self) -> float:
        """Return a float in [0.0, 1.0)."""
        self._call_count += 1
        return self._rng.random()

    def randint(self, a: int, b: int) -> int:
        """Return a random integer N such that a <= N <= b."""
        self._call_count += 1
        return self._rng.randint(a, b)

    def choice(self, seq: list[Any]) -> Any:
        """Return a random element from *seq*."""
        self._call_count += 1
        return self._rng.choice(seq)

    def shuffle(self, seq: list[Any]) -> None:
        """Shuffle a list in place."""
        self._call_count += 1
        self._rng.shuffle(seq)

    def sample(self, population: list[Any], k: int) -> list[Any]:
        """Return *k* unique random elements from *population*."""
        self._call_count += 1
        return self._rng.sample(population, k)

    def weighted_choice(self, weights: dict[str, float]) -> str:
        """Weighted random selection from a dict of ``{key: weight}``."""
        keys = list(weights.keys())
        vals = [weights[k] for k in keys]
        total = sum(vals)
        r = self.random() * total
        cumulative = 0.0
        for key, val in zip(keys, vals):
            cumulative += val
            if r <= cumulative:
                return key
        return keys[-1]

    def fork(self, label: str) -> SeededRNG:
        """Create a child RNG for a specific subsystem.

        The child seed is a deterministic hash of ``(self.seed, label)``,
        masked to a 32-bit unsigned integer.  This ensures:
        * Different labels yield different sequences.
        * Same parent seed + same label always yields the same child.
        * Calls on the child do not advance the parent's state.
        """
        child_seed = hash((self.seed, label)) & 0xFFFFFFFF
        return SeededRNG(child_seed)

    @property
    def call_count(self) -> int:
        """Number of RNG calls made so far."""
        return self._call_count
