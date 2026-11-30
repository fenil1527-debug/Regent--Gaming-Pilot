# OSROKBOT/memory/hybrid_retriever.py
"""
Multi-Index Hybrid Retrieval Module (Step 5, Part 4, Part 15).
Combines deterministic heuristic rule matching with feature vector similarity search
over episodic experience replay buffers.
"""

from __future__ import annotations

import collections
import math
import time
from uuid import uuid4
from typing import Any, Dict, List, Optional, Tuple

from schema.game_state import GameState, ResourceType


class EpisodicTransition:
    def __init__(
        self,
        transition_id: str,
        state_features: List[Optional[float]],
        action_name: str,
        outcome: str,
        reward: float,
        timestamp: float,
        rule_tag: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ):
        self.transition_id = transition_id
        self.state_features = state_features
        self.action_name = action_name
        self.outcome = outcome
        self.reward = reward
        self.timestamp = timestamp
        self.rule_tag = rule_tag
        self.context = context or {}


class HybridRetriever:
    """
    Dual-Index Retrieval Engine combining:
      1. Exact Heuristic Signature Lookups (O(1) rule index for deterministic patterns).
      2. Normalized State Vector Similarity (Cosine similarity over game states).
    """

    def __init__(self, max_buffer_size: int = 1000):
        if max_buffer_size < 1:
            raise ValueError("Replay capacity must be positive.")
        self.max_buffer_size = max_buffer_size

        # In-memory bounded replay buffer (FLAW-05 memory constraint)
        self.buffer: collections.deque[EpisodicTransition] = collections.deque(
            maxlen=max_buffer_size
        )

        # Index 1: Heuristic Rule Index {rule_tag: list of transition references}
        self.rule_index: Dict[str, List[EpisodicTransition]] = collections.defaultdict(list)

    @staticmethod
    def extract_state_vector(state: GameState) -> List[Optional[float]]:
        """
        Extracts a normalized numerical feature vector representing game state:
          - Food, Wood, Stone, Gold ratios (normalized against reference 100k)
          - City Level (normalized against 25)
          - Active march ratio (active / max)
        """
        balances = (
            state.get_effective_liquid_resource(kind)
            for kind in (ResourceType.FOOD, ResourceType.WOOD, ResourceType.STONE, ResourceType.GOLD)
        )
        return [
            *(min(value / 100_000.0, 5.0) if value is not None else None for value in balances),
            min(state.city_level / 25.0, 1.0) if state.city_level is not None else None,
            min(state.active_marches_count / state.max_marches_count, 1.0)
            if state.active_marches_count is not None else None,
        ]

    def record_transition(
        self,
        state: GameState,
        action_name: str,
        outcome: str,
        reward: float,
        rule_tag: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Stores a state-action-outcome transition in the dual-index buffer."""
        t_id = f"tx_{uuid4()}"
        vec = self.extract_state_vector(state)

        tx = EpisodicTransition(
            transition_id=t_id,
            state_features=vec,
            action_name=action_name,
            outcome=outcome,
            reward=reward,
            timestamp=time.time(),
            rule_tag=rule_tag,
            context=context,
        )

        if len(self.buffer) == self.max_buffer_size:
            evicted = self.buffer.popleft()
            if evicted.rule_tag in self.rule_index:
                matches = self.rule_index[evicted.rule_tag]
                if matches and matches[0] is evicted:
                    matches.pop(0)
                    if not matches:
                        del self.rule_index[evicted.rule_tag]
        self.buffer.append(tx)
        if rule_tag:
            self.rule_index[rule_tag].append(tx)
            # Prune index to last 100 for any given tag
            if len(self.rule_index[rule_tag]) > 100:
                self.rule_index[rule_tag] = self.rule_index[rule_tag][-100:]

        return t_id

    @staticmethod
    def _cosine_similarity(vec_a: List[Optional[float]], vec_b: List[Optional[float]]) -> float:
        observed = [(a, b) for a, b in zip(vec_a, vec_b) if a is not None and b is not None]
        dot = sum(a * b for a, b in observed)
        norm_a = math.sqrt(sum(a * a for a, _ in observed))
        norm_b = math.sqrt(sum(b * b for _, b in observed))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b))) * len(observed) / len(vec_a)

    def query_by_similarity(
        self, query_state: GameState, top_k: int = 3
    ) -> List[Tuple[EpisodicTransition, float]]:
        """
        Finds the top-K most similar historical transitions using cosine similarity.
        Returns list of (transition, similarity_score).
        """
        if top_k <= 0 or not self.buffer:
            return []

        query_vec = self.extract_state_vector(query_state)
        scored: List[Tuple[EpisodicTransition, float]] = []

        for tx in self.buffer:
            sim = self._cosine_similarity(query_vec, tx.state_features)
            scored.append((tx, round(sim, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def query_by_rule(self, rule_tag: str, limit: int = 5) -> List[EpisodicTransition]:
        """Queries historical transitions matching a deterministic heuristic rule tag."""
        return self.rule_index.get(rule_tag, [])[-limit:] if limit > 0 else []

    def hybrid_retrieve(
        self,
        query_state: GameState,
        rule_tag: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Combines rule matching and vector similarity.
        Prioritizes exact rule hits (Part 9 & Part 15), enriched by nearest historical states.
        """
        rule_hits = self.query_by_rule(rule_tag, limit=top_k) if rule_tag else []
        similar_hits = self.query_by_similarity(query_state, top_k=top_k)

        return {
            "query_timestamp": time.time(),
            "rule_tag": rule_tag,
            "rule_matches_count": len(rule_hits),
            "rule_matches": [
                {
                    "tx_id": t.transition_id,
                    "action": t.action_name,
                    "outcome": t.outcome,
                    "reward": t.reward,
                }
                for t in rule_hits
            ],
            "similarity_matches": [
                {
                    "tx_id": t.transition_id,
                    "action": t.action_name,
                    "outcome": t.outcome,
                    "similarity": score,
                    "reward": t.reward,
                }
                for t, score in similar_hits
            ],
        }
