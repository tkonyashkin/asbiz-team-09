from dataclasses import replace

import pytest

from company.agent import run_day_agent
from company.scenarios import DayEvent, generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry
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
