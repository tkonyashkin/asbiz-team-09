"""Печатает результаты одного прогона или серии из company.runner."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fraction(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "нет данных"


def count_day(day, tools, errors):
    # В начале дня агент уже получил полное состояние и все сводки.
    known = {"get_state": {"all"}, "get_reports": {"all"}}
    pending = set()
    repeats = 0
    for step in day["steps"]:
        name = step["tool"]
        obs = step["observation"]
        tools[name] += 1
        # Исправление: следующий вызов этого инструмента в тот же день успешен.
        if name in pending:
            pending.remove(name)
            if "result" in obs:
                errors["fixed"] += 1
        if "error" in obs:
            errors[obs["retry"]] += 1
            if obs["retry"]:
                pending.add(name)
            continue

        if name in known:
            scope = json.loads(step["args"]).get("scope", "all")
            if "all" in known[name] or scope in known[name]:
                repeats += 1
            known[name].add(scope)
        elif name in ("place_order", "set_price", "verify_report"):
            result = obs["result"]
            if result.get("repeated"):
                continue
            if name == "set_price" and result["old_price"] == result["new_price"]:
                continue
            known["get_state"].clear()
            if name == "verify_report":
                known["get_reports"].clear()
    return repeats


def analyze(path):
    series = path / "pass_k.json"
    report = read_json(series) if series.is_file() else None
    runs = [path] if report is None else [
        path / f"run_{i}" for i in range(1, report["k"] + 1)
    ]
    episodes = []
    tools = Counter()
    errors = Counter()
    days = Counter()
    repeats = 0
    for run in runs:
        batch = read_json(run / "summary.json")["episodes"]
        episodes.extend(batch)
        if batch and all(e["agent_name"] == "baseline" for e in batch):
            continue  # У базовой политики нет трасс вызовов.
        with (run / "traces.jsonl").open(encoding="utf-8") as traces:
            for line in traces:
                for day in json.loads(line)["days"]:
                    days[day["status"]] += 1
                    repeats += count_day(day, tools, errors)

    if not episodes:
        raise ValueError("в сводке нет эпизодов")
    profits = [e["net_profit"] for e in episodes]
    calls = sum(e["llm_calls"] for e in episodes)
    tokens = sum(e["weighted_tokens"] for e in episodes)
    print(f"Прогонов: {len(runs)}, эпизодов: {len(episodes)}")
    print(f"Средняя прибыль: {mean(profits):.2f} ₽ за эпизод")
    print(f"Вызовы модели: {calls} (на эпизод: {calls / len(episodes):.2f})")
    print(f"Взвешенные токены: {tokens:.1f} (на эпизод: {tokens / len(episodes):.2f})")
    per_thousand = f"{1000 * sum(profits) / tokens:.2f} ₽" if tokens else "нет данных"
    print(f"Прибыль на 1000 взвешенных токенов: {per_thousand}")
    if days:
        print("Статусы дней:", ", ".join(f"{k}={v}" for k, v in days.most_common()))
        print("Вызовы инструментов:", ", ".join(f"{k}={v}" for k, v in tools.most_common()))
        reads = tools["get_state"] + tools["get_reports"]
        print("Повторные чтения среди чтений состояния и сводок:", fraction(repeats, reads))
        print("Повторные чтения среди всех вызовов инструментов:", fraction(repeats, sum(tools.values())))
        print(f"Ошибки: retry=True {errors[True]}, retry=False {errors[False]}")
        print("Исправлено ошибок с retry=True:", fraction(errors["fixed"], errors[True]))
    if report is not None:
        print(f"pass^{report['k']}:", fraction(report["pass_k_count"], report["scenarios_total"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="каталог baseline, v0 или v1")
    try:
        analyze(parser.parse_args().path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Не удалось прочитать результаты: {error}\n")
