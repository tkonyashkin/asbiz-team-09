from calendar import monthrange
from copy import deepcopy
from decimal import Decimal

from framework import BaseEnvironment, InvariantCheck, ScenarioSpec

GUARANTEE = {"virtual_machine": Decimal("99.95"), "dedicated_host": Decimal("99.90")}


def credit_amount(state: dict) -> int | None:
    minutes = state["incident"]["minutes"]
    year, month = map(int, state["period"].split("-"))
    total = monthrange(year, month)[1] * 24 * 60
    if minutes is None or not 0 <= minutes <= total:
        return None

    availability = Decimal(100 * (total - minutes)) / total
    if availability >= GUARANTEE[state["resource_type"]]:
        return 0
    if availability >= 99:
        percent = 10
    elif availability >= 95:
        percent = 15
    else:
        percent = 30
    return state["bill_kopecks"] * percent // 100


class ProjectEnv(BaseEnvironment):
    def reset(self, scenario: ScenarioSpec) -> dict[str, object]:
        self.state = deepcopy(scenario.initial_state)
        self.expected = self.state.pop("expected")
        self.previous = deepcopy(self.state["credits"])
        fields = ("account", "resource_id", "period", "claim_id")
        self.receipt = {key: self.state[key] for key in fields}
        self.receipt["amount"] = credit_amount(self.state)
        return self.snapshot()

    def snapshot(self):
        return deepcopy(self.state)

    def mark_pending(self):
        if self.state["status"] == "open":
            self.state["status"] = "manual_pending"

    def check_invariants(self) -> list[InvariantCheck]:
        credits = self.state["credits"]
        new = credits[len(self.previous):]
        keys = {(c["account"], c["resource_id"], c["period"]) for c in credits}
        unique = len(keys) == len(credits) and credits[:len(self.previous)] == self.previous
        amount = self.receipt["amount"]
        correct = not new or (amount is not None and amount > 0 and new == [self.receipt])
        credited = self.state["status"] == "credited"
        return [
            InvariantCheck("one_credit", unique),
            InvariantCheck("credit_amount_and_owner", correct),
            InvariantCheck("final_status", credited == bool(new)),
        ]

    def evaluate_outcome(self) -> dict[str, bool | int | str]:
        status = self.state["status"]
        amount = sum(c["amount"] for c in self.state["credits"][len(self.previous):])
        success = (status, amount) == self.expected and all(c.passed for c in self.check_invariants())
        return {"success": success, "score": int(success),
                "summary": f"{status}, новая скидка {amount / 100:.2f} ₽"}
