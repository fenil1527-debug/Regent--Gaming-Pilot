"""Turn verified outcomes into scoped prerequisite evidence."""

from schema.game_state import GameState, ObservationStatus
from simulator.engine import FailureKind, SimAction
from learning.verified_rules import Prerequisite, VerifiedRules


class FailureDiagnostics:
    def __init__(self, rules: VerifiedRules, *, game: str, version: str) -> None:
        self.rules = rules
        self.game = game
        self.version = version

    def observe(
        self, state: GameState, action: SimAction, outcome: dict, *, event_id: str
    ) -> None:
        level = state.city_level
        if state.global_status != ObservationStatus.VERIFIED or level is None:
            return
        scope = {"game": self.game, "version": self.version, "action": action.action_type}
        candidates = self.rules.prerequisites(**scope)
        if outcome.get("success"):
            for rule in candidates:
                if level < rule.minimum_city_level:
                    self.rules.record_evidence(rule, event_id, supports=False, status=state.global_status)
        elif (
            outcome.get("failure_reason") == "CITY_LEVEL_PREREQUISITE"
            and FailureKind.ACTION in outcome.get("failures", ())
        ):
            # Failure at L establishes a lower bound of L + 1, without revealing the true threshold.
            inferred = Prerequisite(**scope, minimum_city_level=level + 1)
            for rule in dict.fromkeys((*candidates, inferred)):
                if level >= rule.minimum_city_level - 1:
                    self.rules.record_evidence(rule, event_id, supports=True, status=state.global_status)
