"""Three-day game with a day-zero upgrade and one event entry window."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    gold: int = 100
    upgrade_cost: int = 60
    entry_cost: int = 70
    daily_income: int = 0
    deadline: int = 1
    upgrade_power: int = 5
    event_power: int = 20

    def __post_init__(self):
        if (min(self.gold, self.daily_income) < 0 or not 1 <= self.deadline <= 3
                or min(self.upgrade_cost, self.entry_cost, self.upgrade_power, self.event_power) <= 0):
            raise ValueError("Invalid three-day budget scenario")


@dataclass(frozen=True)
class Outcome:
    action: str
    gold_after_decision: int
    gold_at_entry: int
    entered: bool
    final_gold: int
    power_day_three: int


def play_round(budget: Budget, action: str) -> Outcome:
    if action not in ("buy", "save") or (action == "buy" and budget.gold < budget.upgrade_cost):
        raise ValueError("Illegal initial decision")
    gold = budget.gold - (budget.upgrade_cost if action == "buy" else 0)
    after_decision = gold
    power = budget.upgrade_power if action == "buy" else 0
    for day in range(1, 4):
        gold += budget.daily_income
        if day == budget.deadline:
            at_entry = gold
            entered = gold >= budget.entry_cost
            if entered:
                gold -= budget.entry_cost
                power += budget.event_power
    return Outcome(action, after_decision, at_entry, entered, gold, power)


@dataclass(frozen=True)
class BudgetLesson:
    scenario: Budget
    actual: Outcome
    alternative: Outcome

    @classmethod
    def verify(cls, scenario, observed):
        if observed.action != "buy" or observed.entered or play_round(scenario, "buy") != observed:
            return None
        saved = play_round(scenario, "save")
        if not saved.entered:
            return None
        return cls(scenario, observed, saved)


def choose_budget_action(budget: Budget, lessons) -> str:
    # Both arms know prices, income and reward values. Only prior verified outcomes differ.
    evidence = {True: [], False: []}
    for lesson in lessons:
        for outcome in (lesson.actual, lesson.alternative):
            covered = outcome.gold_at_entry >= lesson.scenario.entry_cost
            evidence[covered].append(int(outcome.entered))

    def expected_power(action):
        buying = action == "buy"
        projected = budget.gold + budget.deadline * budget.daily_income - (budget.upgrade_cost if buying else 0)
        observations = evidence[projected >= budget.entry_cost]
        event_chance = sum(observations) / len(observations) if observations else 0.0
        return (budget.upgrade_power if buying else 0) + event_chance * budget.event_power

    actions = ("buy", "save") if budget.gold >= budget.upgrade_cost else ("save",)
    return max(actions, key=expected_power)
