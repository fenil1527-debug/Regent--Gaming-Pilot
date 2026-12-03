"""Pre-dispatch invariants and version-scoped prerequisite evidence."""

from dataclasses import dataclass, field

from schema.game_state import GameState, MarchStatus, ObservationStatus, ResourceType, TileType
from simulator.engine import (
    RESEARCH_COST, RESOURCE_TILES, TRAINING_COST, UPGRADE_COST,
    SimAction, SimActionType, StrategySimulator,
)


@dataclass(frozen=True)
class Prerequisite:
    game: str
    version: str
    action: SimActionType
    minimum_city_level: int


@dataclass
class PrerequisiteEvidence:
    supporting_events: set[str] = field(default_factory=set)
    contradicted: bool = False

    @property
    def verified(self) -> bool:
        return len(self.supporting_events) >= 5 and not self.contradicted


class VerifiedRules:
    def __init__(self) -> None:
        self._evidence: dict[Prerequisite, PrerequisiteEvidence] = {}

    def evidence_items(self):
        return self._evidence.items()

    def restore_evidence(self, rule, events, contradicted):
        self._evidence[rule] = PrerequisiteEvidence(set(events), contradicted)

    def record_evidence(
        self,
        prerequisite: Prerequisite,
        event_id: str,
        *,
        supports: bool,
        status: ObservationStatus,
    ) -> None:
        """Record an independently verified diagnostic observation."""
        if status != ObservationStatus.VERIFIED or not event_id:
            return
        evidence = self._evidence.setdefault(prerequisite, PrerequisiteEvidence())
        if supports:
            evidence.supporting_events.add(event_id)
        else:
            evidence.contradicted = True

    def prerequisites(self, *, game: str, version: str, action: SimActionType) -> tuple[Prerequisite, ...]:
        return tuple(
            rule for rule in self._evidence
            if (rule.game, rule.version, rule.action) == (game, version, action)
        )

    def is_verified(self, prerequisite: Prerequisite) -> bool:
        evidence = self._evidence.get(prerequisite)
        return evidence is not None and evidence.verified

    def minimum_city_level(self, action: SimActionType, *, game: str, version: str) -> int | None:
        return max(
            (rule.minimum_city_level for rule in self.prerequisites(game=game, version=version, action=action)
             if self.is_verified(rule)),
            default=None,
        )

    def rejection_reason(
        self, state: GameState, action: SimAction, *, game: str, version: str,
        use_learned_rules: bool = True,
    ) -> str | None:
        if action.action_type == SimActionType.NOOP:
            return None
        if state.global_status != ObservationStatus.VERIFIED:
            return "Game state is unverified."
        is_simulation = state.operational_mode == "SIM_MODE"
        if not is_simulation and not state.is_fresh():
            return "Game state is stale."

        costs = {
            SimActionType.UPGRADE_BUILDING: (action.amount or UPGRADE_COST, (ResourceType.FOOD, ResourceType.WOOD)),
            SimActionType.TRAIN_TROOPS: (TRAINING_COST, (ResourceType.FOOD,)),
            SimActionType.RESEARCH: (RESEARCH_COST, (ResourceType.GOLD,)),
        }
        if action.action_type in (SimActionType.UPGRADE_BUILDING, SimActionType.RESEARCH):
            if state.city_queue_remaining_sec:
                return "The city project queue is busy."
        if action.action_type in costs:
            cost, resources = costs[action.action_type]
            if cost < 0:
                return "Resource cost must be positive."
            for resource in resources:
                account = state.resources.get(resource)
                balance = state.get_effective_liquid_resource(resource)
                if (account is None or account.status != ObservationStatus.VERIFIED or balance is None
                        or (not is_simulation and not account.is_fresh(state.freshness_decay_sec))):
                    return f"{resource.value} balance is unverified or stale."
                if balance < cost:
                    return f"Insufficient available {resource.value.lower()}."

        if action.action_type in (
            SimActionType.DISPATCH_GATHER_MARCH, SimActionType.DISPATCH_ATTACK_MARCH
        ):
            active = state.active_marches_count
            if active is None or active >= state.max_marches_count:
                return "An open march slot could not be verified."
            if not any(
                march.march_id == action.march_id and march.status == MarchStatus.IDLE
                for march in state.marches
            ):
                return "The selected march is unavailable."
            if is_simulation:
                target = state.tiles.get(f"{action.target_x}_{action.target_y}")
                if action.action_type == SimActionType.DISPATCH_GATHER_MARCH:
                    if target is None or target.tile_type not in RESOURCE_TILES or not target.remaining_resources:
                        return "The target resource tile is unavailable."
                elif target is None or target.tile_type != TileType.BARBARIAN_CAMP:
                    return "The target camp is unavailable."

        if action.action_type == SimActionType.RECALL_MARCH and not any(
            march.march_id == action.march_id
            and march.status in (MarchStatus.MOVING_TO_TARGET, MarchStatus.GATHERING)
            for march in state.marches
        ):
            return "The selected march cannot be recalled."

        if use_learned_rules:
            minimum = self.minimum_city_level(action.action_type, game=game, version=version)
            if minimum is not None and (state.city_level is None or state.city_level < minimum):
                return f"Requires verified city level {minimum} or higher."
        return None

    def step(
        self, simulator: StrategySimulator, action: SimAction, *, game: str, version: str,
        dt: float = 1.0,
    ) -> tuple[GameState, float, bool, bool, dict]:
        """Apply the gate before dispatching an action to the headless simulator."""
        state = simulator.get_state()
        reason = self.rejection_reason(state, action, game=game, version=version)
        if reason is not None:
            return state, 0.0, False, False, {"success": False, "blocked_reason": reason}
        return simulator.step(action, dt=dt)
