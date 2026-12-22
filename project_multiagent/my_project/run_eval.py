"""Парное сравнение Single и Multi на заявках о простое."""

import argparse
import json
from pathlib import Path

from framework import FakeLLM, ScenarioSpec, load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry, close_reason


def _fake_model(scenario: ScenarioSpec, *, multi: bool) -> FakeLLM:
    state = scenario.initial_state
    claim_id = state["claim_id"]
    incident = state["incident"]
    resource = {"resource_id": state["resource_id"], "day": incident["day"]}
    steps = [{"tool": "read_claim"}]
    if multi:
        steps.append(json.dumps({"claim_id": claim_id, **resource}))
    steps.append({"tool": "read_monitoring", "args": resource})
    if multi:
        steps.append(json.dumps({
            "claim_id": claim_id,
            "incident_id": incident["incident_id"],
            "minutes": incident["minutes"],
        }))

    # Выбираем действие по состоянию заявки, не читая эталон expected.
    status, rule_id = close_reason(state) or ("credited", state["resource_type"])
    topic = "availability" if rule_id == state["resource_type"] else rule_id
    args = {"claim_id": claim_id, "rule_id": rule_id, "idempotency_key": claim_id}
    if status != "credited":
        args["status"] = status
    steps.extend([
        {"tool": "read_bill"},
        {"tool": "search_sla", "args": {"topic": topic}},
        {"tool": "apply_credit" if status == "credited" else "close_claim", "args": args},
        status,
    ])
    return FakeLLM(steps)


def fake_multi(scenario, run_index):
    return _fake_model(scenario, multi=True)


def fake_single(scenario, run_index):
    return _fake_model(scenario, multi=False)


def run(out, k=2, *, live=False):
    if live:
        model = load_gateway_llm()

        def live_factory(scenario, run_index):
            return model

        multi_factory = single_factory = live_factory
    else:
        multi_factory, single_factory = fake_multi, fake_single
    return run_comparison(ProjectEnv, build_registry, SCENARIOS, ProjectOrchestrator(approve=approve_action),
                          build_single(), multi_factory, single_factory, out, k,
                          provenance="deepseek" if live else "fakellm")


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"),
                        help="каталог результатов (по умолчанию: runs/my_project)")
    parser.add_argument("--k", type=int, default=2,
                        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)")
    parser.add_argument("--live", action="store_true", help="запустить сравнение с моделью вместо FakeLLM")
    args = parser.parse_args()
    if not SCENARIOS:
        parser.error("для сравнения нужен хотя бы один сценарий")
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    try:
        run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
