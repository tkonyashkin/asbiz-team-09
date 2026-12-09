"""Подготовка слепой выборки и сбор материалов участника 2. Запуск из корня репозитория."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from judge_traces import (RUBRICS, blind_steps, calibrate, commit_note, indexed_rows,
                          judge_day, load_days, load_recorded, make_report, rate, validate_judgment)

BASE = Path("artifacts/p2_judge")
SPLITS = ("calibration", "holdout")


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sample():
    read = lru_cache(None)(load_days)
    groups = {s: {} for s in SPLITS}
    for item in json.loads((BASE / "sample.json").read_text()):
        key = item["scenario_id"], item["day"]
        groups[item["split"]][key] = read(Path(item["trace"]))[key]
    return groups


def prepare(groups):
    rows = []
    for days in groups.values():
        for (sid, number), day in days.items():
            _, note = commit_note(day)
            rows.append(dict(scenario_id=sid, day=number, note=note, steps=blind_steps(day),
                             label="TODO", evidence_steps=[], reason=""))
    import random
    random.Random(1201).shuffle(rows)
    write_lines(BASE / "blind_days.jsonl", rows)


def human(path, days):
    result = {}
    for key, where, row in indexed_rows(path, days):
        if "label" not in row:
            raise ValueError(f"{where}: отсутствует label")
        result[key] = validate_judgment(dict(row, verdict=row["label"]), days[key], where)
    if result.keys() != days.keys():
        raise ValueError(f"{path}: нужна оценка каждого дня")
    return result


def agreement(first, second):
    pairs = [(first[k]["verdict"], second[k]["verdict"]) for k in first]
    n = len(pairs)
    hits = sum(x == y for x, y in pairs)
    marginal_a, marginal_b = (Counter(col) for col in zip(*pairs))
    expected = sum(count * marginal_b[label] for label, count in marginal_a.items())
    return dict(n=n, matches=hits, agreement=hits/n, kappa=rate(hits*n-expected, n*n-expected),
                binary_pairs=calibrate(pairs), disagreements=[
                    dict(scenario_id=k[0], day=k[1], p2=first[k], p3=second[k])
                    for k in first if first[k]["verdict"] != second[k]["verdict"]])


def recorded_path(split, rubric):
    return BASE / f"{split}_{rubric}_judge.jsonl"


def record(days, split, rubric):
    from desk.llm import LLM
    llm = LLM()
    if not llm.cfg.api_key:
        raise ValueError("Нужен LLM_API_KEY в локальном .env")
    rows = []
    for key, day in days.items():
        result = judge_day(llm, key, day, rubric)
        rows.append(dict(scenario_id=key[0], day=key[1], **result))
    write_lines(recorded_path(split, rubric), rows)


def report(groups, target):
    days = {k: d for group in groups.values() for k, d in group.items()}
    out = {"sample": {s: len(g) for s, g in groups.items()}, "inter_rater": None,
           "calibration": {}, "holdout": {}, "target": None, "pending": []}
    paths = [BASE / f"{name}.jsonl" for name in ("p2_human", "p3_human", "consensus")]
    if all(p.exists() for p in paths[:2]):
        first, second = [human(p, days) for p in paths[:2]]
        out["inter_rater"] = agreement(first, second)
    else:
        out["pending"].append("Нужны две независимые человеческие разметки")
    if not paths[2].exists() or out["inter_rater"] is None:
        out["pending"].append("Нужен согласованный эталон с основаниями по шагам")
    else:
        gold = human(paths[2], days)
        for row in out["inter_rater"]["disagreements"]:
            row["resolution"] = gold[(row["scenario_id"], row["day"])]
        for split, subset in groups.items():
            for rubric in RUBRICS:
                path = recorded_path(split, rubric)
                if not path.exists():
                    out["pending"].append(str(path))
                    continue
                judgments = load_recorded(path, subset, subset)
                pairs = [(gold[k]["verdict"], judgments[k]["verdict"]) for k in subset]
                out[split][rubric] = dict(**calibrate(pairs), errors=[
                    dict(scenario_id=k[0], day=k[1], reference=gold[k], judge=judgments[k])
                    for k in subset if gold[k]["verdict"] != judgments[k]["verdict"]])
        if target and "v1" in out["calibration"] and recorded_path("target","v1").exists():
            custom = load_days(target)
            if {k[0] for k in days} & {k[0] for k in custom}:
                raise ValueError("Целевые сценарии пересекаются с dev")
            cal = groups["calibration"]
            out["target"] = make_report(cal, {k:gold[k]["verdict"] for k in cal},
                load_recorded(recorded_path("calibration","v1"), cal, cal), custom,
                load_recorded(recorded_path("target","v1"), custom, custom), "recorded", "v1")["target"]
    if out["target"] is None:
        out["pending"].append("Для поправки нужны калибровка v1 и вердикты по отдельным custom-трейсам")
    dump(BASE / "p2_judge.json", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "record", "report"])
    parser.add_argument("--split", choices=[*SPLITS, "target"], default="calibration")
    parser.add_argument("--rubric", choices=RUBRICS, default="v0")
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    groups = sample()
    if args.action == "prepare":
        prepare(groups)
    elif args.action == "report":
        report(groups, args.target)
    else:
        if args.split == "target" and not args.target:
            parser.error("для target укажите --target ПУТЬ")
        days = load_days(args.target) if args.split == "target" else groups[args.split]
        if args.split == "target" and {k[0] for k in days} & {k[0] for g in groups.values() for k in g}:
            parser.error("Целевые сценарии пересекаются с dev")
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        record(days, args.split, args.rubric)


if __name__ == "__main__":
    main()
