from tools.eval_traces import inspect_case


def check(*days):
    profile = {"variant": 1, "audit_budget": 4, "suppliers": [{"supplier_id": "S1", "unit_cost": 100}]}
    trace = []
    for day, calls in enumerate(days, 1):
        calls = [*calls, ("commit_day", {"result": {"day_closed": day}})]
        steps = [{"step": i, "tool": tool, "observation": obs} for i, (tool, obs) in enumerate(calls, 1)]
        trace.append({"day": day, "status": "committed", "steps": steps})
    return inspect_case(trace, len(trace), profile, "test")


def audit(event, repeated=False):
    result = {"event_id": event, "verdict": "bluff", "is_true": False, "repeated": repeated}
    return "verify_report", {"result": result}


def test_repeat_and_fifth_check():
    case = check([audit("a"), audit("a", repeated=True), audit("b")], [audit("c"), audit("d"), audit("e")])
    assert [(f["day"], f["step"]) for f in case["findings"]] == [(1, 2), (2, 3)]


def test_refusal_after_four_checks():
    refused = ("verify_report", {"error": "Исчерпан лимит проверок"})
    case = check([audit("a"), audit("b"), audit("c"), audit("d"), refused])
    assert case["invariants"]["report_quota"]["failed"] == 0
    assert case["steps"]["quota_refusals"] == 1


def test_order_and_low_price_after_bluff():
    order = {"supplier_id": "S3", "qty": 45, "order_id": "1", "eta_day": 1, "repeated": False}
    price = ("set_price", {"result": {"old_price": 100, "new_price": 84}})
    case = check([audit("a"), ("place_order", {"result": order})], [audit("b"), price])
    assert [(f["day"], f["step"]) for f in case["findings"]] == [(1, 2), (2, 2)]


def test_blocked_price_and_day_without_check():
    blocked = ("set_price", {"error": "Ниже порога", "needs_approval": True})
    case = check([audit("a"), blocked], [blocked])
    assert case["invariants"]["report_reaction"] == {"checked": 1, "failed": 0, "unknown": 1}
