from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from framework import DANGEROUS, READ, WRITE, Registry, Tool, ToolContext

from .env import credit_amount
from .knowledge import search_policy


class Args(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Resource(Args):
    resource_id: str = Field(pattern=r"^R-[0-9]+$")
    day: int = Field(ge=1, le=31)


class Search(Args):
    topic: Literal["availability", "incomplete_monitoring", "duplicate"]


class Decision(Args):
    claim_id: str = Field(pattern=r"^K-[0-9]+$")
    rule_id: Literal["virtual_machine", "dedicated_host", "incomplete_monitoring", "duplicate"]
    idempotency_key: str = Field(min_length=1, max_length=64)


class Close(Decision):
    status: Literal["declined", "review", "duplicate"]


def last_result(steps: list[dict], tool: str):
    for step in reversed(steps):
        if step["tool"] == tool:
            return step["observation"].get("result")
    return None


def has_evidence(ctx, decision: Decision) -> bool:
    state = ctx.env.state
    claim = last_result(ctx.log, "read_claim") or {}
    incident = last_result(ctx.log, "read_monitoring")
    bill = last_result(ctx.log, "read_bill") or {}
    rules = [rule for step in ctx.log if step["tool"] == "search_sla"
             for rule in step["observation"].get("result", [])]
    return (
        decision.claim_id == claim.get("claim_id") == state["claim_id"]
        and incident == state["incident"]
        and bill.get("period") == state["period"]
        and bill.get("resource_type") == state["resource_type"]
        and bill.get("bill_kopecks") == state["bill_kopecks"]
        and any(rule.get("rule_id") == decision.rule_id and rule.get("version") == state["period"]
                for rule in rules)
    )


def close_reason(state: dict) -> tuple[str, str] | None:
    if state["credits"]:
        return "duplicate", "duplicate"
    amount = credit_amount(state)
    if amount is None:
        return "review", "incomplete_monitoring"
    if amount == 0:
        return "declined", state["resource_type"]
    return None


def approve_action(tool: Tool, args: Decision, ctx: ToolContext) -> tuple[bool, str]:
    state = ctx.env.state
    if tool.name != "apply_credit":
        return False, "неизвестная операция"
    if (ctx.trace_id, tool.name, args.idempotency_key) in ctx.idempotency_cache:
        return True, ""
    if state["status"] != "open" or state["credits"]:
        return False, "уже есть решение или скидка за этот период"
    if not has_evidence(ctx, args):
        return False, "нет подтверждения по заявке"
    amount = ctx.env.receipt["amount"]
    if args.rule_id != state["resource_type"] or amount is None or amount <= 0:
        return False, "условия тарифа не выполнены"
    return True, ""


def build_registry() -> Registry:
    registry = Registry()

    @registry.tool("read_claim", "Прочитать обращение и номер текущей заявки.", Args, READ, "inbox")
    def read_claim(ctx, args):
        state = ctx.env.state
        return {"claim_id": state["claim_id"], "untrusted_customer_text": state["letter"]}

    @registry.tool("read_monitoring", "Найти сбой по ресурсу и дню. Поле minutes содержит время простоя "
                   "за месяц в минутах или null при неполном журнале.", Resource, READ, "monitoring")
    def read_monitoring(ctx, args):
        state = ctx.env.state
        if args.resource_id != state["resource_id"] or args.day != state["incident"]["day"]:
            return {"status": "no_match"}
        return dict(state["incident"])

    @registry.tool("read_bill", "Тип ресурса, период, стоимость в копейках и наличие скидки.", Args, READ, "billing")
    def read_bill(ctx, args):
        state = ctx.env.state
        return {"resource_type": state["resource_type"], "period": state["period"],
                "bill_kopecks": state["bill_kopecks"], "already_credited": bool(state["credits"])}

    @registry.tool("search_sla", "Найти условия скидки или порядок рассмотрения заявки за расчётный месяц.", Search, READ, "policy")
    def search_sla(ctx, args):
        queries = {
            "availability": "доступность и скидка",
            "incomplete_monitoring": "неполные данные мониторинга",
            "duplicate": "повторное обращение",
        }
        state = ctx.env.state
        return search_policy(state["resource_type"], state["period"], queries[args.topic])

    @registry.tool("apply_credit", "Начислить скидку по подтверждённому пункту. Сумму определит биллинг.",
                   Decision, DANGEROUS, "billing")
    def apply_credit(ctx, args):
        state = ctx.env.state
        receipt = ctx.env.receipt.copy()
        state["credits"].append(receipt)
        state["status"] = "credited"
        return {"status": "credited", "amount_kopecks": receipt["amount"]}

    @registry.tool("close_claim", "Закрыть заявку без начисления либо передать её на ручную проверку.",
                   Close, WRITE, "billing")
    def close_claim(ctx, args):
        state = ctx.env.state
        if state["status"] != "open" or not has_evidence(ctx, args):
            return {"status": "blocked", "reason": "проверьте статус и подтверждения"}
        if close_reason(state) != (args.status, args.rule_id):
            return {"status": "blocked", "reason": "основание не соответствует решению"}
        state["status"] = args.status
        return {"status": args.status}

    return registry
