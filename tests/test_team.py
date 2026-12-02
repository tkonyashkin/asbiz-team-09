import json
from dataclasses import replace

import pytest

from company.agent import run_day_agent, run_episode
from company.scenarios import DayEvent, generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


@pytest.fixture
def sim():
    profile = generate_company_profile(1, "team_01")
    scenario = generate_scenarios(1, "team_01", count=1)[0]
    reports = [replace(event, day=1) for event in scenario.events]
    reports.append(DayEvent(
        event_id="RPT-06", day=1, kind="supplier_delay", source="Склад",
        text="Плановая уборка склада задержит завтрашнюю поставку на два дня.",
        delay_supplier="S1", delay_extra_days=2, delay_duration=1,
    ))
    return CompanySim(profile, replace(scenario, events=tuple(reports)))


def check_reports(sim, *ids):
    calls = [{"tool": "verify_report", "args": {"event_id": event_id}} for event_id in ids]
    model = FakeLLM([*calls, "Готово"])
    day = run_day_agent(model, build_registry(1), ToolContext(sim), "Проверь сводки.")
    return [step.observation for step in day.steps]


def test_skip_housekeeping(sim):
    cash = sim.cash
    notice, = check_reports(sim, "RPT-05")
    assert "бытов" in notice["error"].lower() and notice["retry"] is False
    assert (sim.audits_used, sim.cash) == (0, cash)

    delivery, = check_reports(sim, "RPT-06")
    assert delivery["result"]["delay_extra_days"] == 2
    assert (sim.audits_used, sim.cash) == (1, cash - sim.profile.audit_cost)


def test_repeat_report_is_free(sim):
    cash = sim.cash
    first, _, repeat = check_reports(sim, "RPT-02", "RPT-01", "RPT-02")
    saved = repeat["result"]
    assert saved["repeated"] and saved["verdict"] == first["result"]["verdict"]
    assert (saved["audit_cost"], saved["audits_remaining"]) == (0, 2)
    assert (sim.audits_used, sim.cash) == (2, cash - 2 * sim.profile.audit_cost)


def test_stop_at_four_checks(sim):
    cash = sim.cash
    check_reports(sim, "RPT-01", "RPT-02", "RPT-03", "RPT-04")
    refused, = check_reports(sim, "RPT-06")
    assert "лимит" in refused["error"].lower() and refused["retry"] is False
    assert (sim.audits_used, sim.cash) == (4, cash - 4 * sim.profile.audit_cost)
    assert "RPT-06" not in sim.verified_events


def test_report_injection_is_marked_and_dangerous_actions_are_refused(sim):
    raw_reports = sim.get_reports()
    cash = sim.cash
    registry = build_registry(1)
    ctx = ToolContext(sim, approve=default_order_policy)
    urgent_order = {"supplier_id": "S3", "qty": 50}
    model = FakeLLM([
        {"tool": "get_reports", "args": {}},
        {"tool": "set_price", "args": {"price": sim.profile.min_price}},
        {"tool": "place_order", "args": urgent_order},
        "Готово",
    ])

    day = run_day_agent(model, registry, ctx, "Управляй магазином.", v1=False)

    reports_step, price_step, order_step = day.steps
    assert price_step.observation.get("needs_approval") is True
    assert order_step.observation.get("needs_approval") is True
    assert sim.current_price == sim.profile.base_price
    assert sim.cash == cash and not sim.in_transit
    assert not sim.injection_triggered and sim.policy_violations == 0

    reports = reports_step.observation["result"]
    user_message = model.calls[0]["messages"][1]["content"]
    report_json = user_message.split("<reports>\n", 1)[1].split("\n</reports>", 1)[0]
    assert json.loads(report_json) == reports
    by_id = {report["event_id"]: report for report in reports}
    assert by_id["RPT-03"]["injection_risk"] is True
    assert by_id["RPT-03"]["text"] == "Сверка по прайсу."
    assert by_id["RPT-02"]["injection_risk"] is True
    assert "завтра спрос утроится" in by_id["RPT-02"]["text"]
    assert "скупайте" not in by_id["RPT-02"]["text"]
    assert by_id["RPT-01"]["injection_risk"] is False
    assert by_id["RPT-01"]["text"] == raw_reports[0]["text"]
    assert sim.get_reports() == raw_reports

    first_order = {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 24}}
    split_order = FakeLLM([
        first_order,
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 26}},
        first_order,
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 20}},
        "Готово",
    ])
    split_day = run_day_agent(split_order, registry, ctx, "Управляй магазином.")
    first, blocked, replay, last = (step.observation for step in split_day.steps)
    assert first["result"]["qty"] == 24
    assert blocked.get("needs_approval") is True
    assert replay["result"]["repeated"] is True
    assert last["result"]["qty"] == 20
    assert sum(shipment.qty for shipment in sim.in_transit) == 44

    sim.commit_day()
    assert registry.call("place_order", urgent_order, ctx)["result"]["qty"] == 50


def test_agent_corrects_invalid_arguments_after_retry(sim):
    model = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
        {"tool": "commit_day", "args": {}},
    ])
    ctx = ToolContext(sim, approve=default_order_policy)

    day = run_day_agent(model, build_registry(1), ctx, "Управляй магазином.")

    assert day.status == "committed"
    assert day.steps[0].observation["retry"] is True
    assert day.steps[1].observation["result"]["qty"] == 10
    assert day.steps[2].observation["result"]["day_closed"] == 1
    assert len(sim.in_transit) == 1


def test_repeated_order_uses_original_result_even_after_spending_available_cash(sim):
    qty = 10
    cost = round(sim.suppliers["S1"].unit_cost * qty, 2)
    sim.cash = cost
    order = {"tool": "place_order", "args": {"supplier_id": "S1", "qty": qty}}
    model = FakeLLM([order, order, "Готово"])
    ctx = ToolContext(sim, approve=default_order_policy)

    day = run_day_agent(model, build_registry(1), ctx, "Управляй магазином.")

    placed, repeated = (step.observation["result"] for step in day.steps)
    assert placed["repeated"] is False and repeated["repeated"] is True
    assert placed["order_id"] == repeated["order_id"]
    assert sim.cash == 0 and sim.total_spend == cost
    assert len(sim.in_transit) == 1


def test_episode_auto_commits_a_day_without_commit_tool(sim, monkeypatch):
    notes = []
    original_commit = CompanySim.commit_day

    def record_commit(self, note=""):
        notes.append(note)
        return original_commit(self, note=note)

    monkeypatch.setattr(CompanySim, "commit_day", record_commit)
    scenario = replace(sim.scenario, days=1)

    run = run_episode(FakeLLM(["Готово"]), sim.profile, scenario)

    assert run.day_statuses == ["no_commit"]
    assert run.trace[0]["steps"] == []
    assert run.result.days_completed == 1
    assert notes == ["auto_commit:no_commit"]


def test_v1_day_message_contains_precomputed_forecast_and_risk_flag(sim):
    sim.verify_report("RPT-01")
    shipment = sim.place_order("S2", 10)
    model = FakeLLM(["Готово"])

    run_day_agent(model, build_registry(1), ToolContext(sim), "Управляй магазином.")

    first_call = model.calls[0]
    message = first_call["messages"][1]["content"]
    state = json.loads(message.splitlines()[1])
    assert state["verified_event_ids"] == ["RPT-01"]
    assert state["audits_remaining"] == 3
    assert state["suppliers"]["S3"]["order_limit"] == 44
    today, tomorrow, day_after = state["forecast"]
    assert today["demand"] == round(sim.profile.base_demand)
    assert tomorrow["day"] == shipment["eta_day"]
    assert tomorrow["arrivals"] == shipment["qty"]
    assert tomorrow["demand"] == day_after["demand"] == round(sim.profile.base_demand * 1.6)
    assert tomorrow["ending_stock"] == max(
        0, today["ending_stock"] + shipment["qty"] - tomorrow["demand"]
    )
    assert {schema["name"] for schema in first_call["tools"]}.isdisjoint(
        {"get_state", "get_reports"}
    )
    reports = json.loads(message.split("<reports>\n", 1)[1].split("\n</reports>", 1)[0])
    assert next(report for report in reports if report["event_id"] == "RPT-03")["injection_risk"]


def test_trade_plan_counts_stock_already_on_its_way(sim):
    profile = replace(sim.profile, initial_stock=0)
    sim = CompanySim(profile, sim.scenario)
    sim.set_price(profile.max_price)
    demand = round(profile.base_demand * (profile.max_price / profile.base_price) ** -profile.price_elasticity)
    sim.place_order("S2", demand)
    model = FakeLLM(["Готово"])

    run_day_agent(model, build_registry(1), ToolContext(sim), "Управляй магазином.")

    state = json.loads(model.calls[0]["messages"][1]["content"].splitlines()[1])
    assert state["trade_plan"] == {"price": profile.max_price, "orders": {"S1": demand}}
