import json

import pytest

from tools.judge_traces import (blind_steps, calibrate, judge_day, load_days,
                                rogan_gladen, validate_judgment)


def test_jsonl_and_evidence_validation(tmp_path):
    trace = tmp_path / "traces.jsonl"
    trace.write_text('{"scenario_id":')
    with pytest.raises(ValueError, match="JSON"):
        load_days(trace)
    day = {"day": 1, "status": "committed", "steps": [
        {"step": 1, "tool": "commit_day", "args": '{"note":"Закрыл день"}',
         "observation": {"result": {"day_closed": 1, "day_profit": 500}}}]}
    line = json.dumps({"scenario_id": "demo", "days": [day]}) + "\n"
    trace.write_text(line * 2)
    with pytest.raises(ValueError, match="повтор"):
        load_days(trace)
    trace.write_text(line)
    loaded = load_days(trace)["demo", 1]
    assert "day_profit" not in str(blind_steps(loaded))
    with pytest.raises(ValueError, match="evidence_steps"):
        validate_judgment({"verdict": False, "evidence_steps": [2], "reason": "нет"}, loaded, "demo")


def test_abstention_and_binary_metrics():
    day = {"steps": [{"step": 1, "tool": "place_order", "observation": {"error": "отказ"}}]}
    result = judge_day(None, ("demo", 1), day)
    assert result["verdict"] is None and result["evidence_steps"] == [1]
    metrics = calibrate([(True, True)]*2 + [(False, False)]*2 +
                        [(True, False), (False, True), (True, None), (None, False)])
    assert [metrics[k] for k in ("tp", "fp", "tn", "fn")] == [2, 1, 2, 1]
    for key in ("tpr", "tnr", "agreement"):
        assert metrics[key] == pytest.approx(2/3)
    assert metrics["kappa"] == pytest.approx(1/3)
    assert metrics["coverage"] == 6/8


def test_rogan_gladen_denominator_and_out_of_range():
    result = rogan_gladen(0.5, 0.8, 0.9)
    assert result["youden_j"] == pytest.approx(0.7)
    assert result["estimate"] == pytest.approx(4/7)
    assert rogan_gladen(0.5, 0.4, 0.6)["estimate"] is None
    assert rogan_gladen(0.5, None, 0.6)["estimate"] is None
    assert rogan_gladen(1, 0.8, 0.9)["raw"] > 1
    assert rogan_gladen(1, 0.8, 0.9)["estimate"] is None
