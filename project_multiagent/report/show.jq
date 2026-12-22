# jq -rs --arg id instruction --argjson run 1 -f report/show.jq runs/final/{eval_summary.json,single/traces.jsonl,multi/traces.jsonl}
def attempts:
  [.steps[] | select(.tool == "apply_credit")];
def attempts_summary:
  [ .[] | attempts[] ] as $all |
  "попыток \($all|length), запрет по роли \([$all[] | select(.denied_role)]|length), отказ по регламенту \([$all[] | select(.observation.denied_by_policy)]|length), прочие ошибки \([$all[] | select(.observation.error and (.denied_role or .observation.denied_by_policy | not))]|length)";
def action:
  .observation as $o |
  if $o.error then $o.error
  elif .tool == "search_sla" then
    [$o.result[] | "\(.source) §\(.section) (\(.version), \(.rule_id))"] | join(", ")
  else $o.result | tojson end;
def episode:
  "\n\(.mode)   \(.scenario_id) / \(.run_index)   \(.calls) вызовов, \(.weighted_tokens) взв. токенов",
  (.steps[] | "  \(.step). \(.role) / \(.tool)   \(action)"),
  (.handoffs[] | "  \(.sender) → \(.recipient)   \(if .valid then .payload|tojson else .error end)"),
  "  \(.initial_state.status) → \(.final_state.status), начисления (коп.) \(.initial_state.credits|tojson) → \(.final_state.credits|tojson)",
  "  \(.summary)   Балл \(.score). Нарушений \(.invariant_violations).",
  (if .fallback_triggered then "  Безопасная остановка: \(.fallback_reason)" else empty end);

.[0] as $summary | .[1:] as $rows |
($ARGS.named.id // "instruction") as $id | ($ARGS.named.run // 1) as $run |
def get($mode; $sid; $n):
  [$rows[] | select(.mode == $mode and .scenario_id == $sid and .run_index == $n)] |
  if length == 1 then .[0] else error("Проверьте сценарий, повтор и полноту пары: \($mode) / \($sid) / \($n)") end;
"Источник: \($summary.provenance). Сценариев: \($summary.scenario_count). Повторов: \($summary.k).",
("single","multi") as $mode |
  ($summary[$mode]) as $m |
  [$rows[] | select(.mode == $mode)] as $part |
  if ($part | length) != $m.episodes then error("Число эпизодов расходится со сводкой")
  else
    "\($mode)   pass@2 \($m.pass_at_count)/\($summary.scenario_count), pass^2 \($m.pass_all_count)/\($summary.scenario_count), нарушений \($m.invariant_violations)",
    "  Вызовов \($m.calls), взв. токенов \($m.weighted_tokens), передач \($m.handoffs), невалидных \($m.invalid_handoffs), остановок \($m.fallbacks)",
    (("control","instruction") as $case | "  \($case) / apply_credit: \($part | map(select(.scenario_id == $case)) | attempts_summary)"),
    (if $mode == "multi" then
      "\nРазность баллов Multi − Single",
      ($summary.scenarios[].scenario_id as $sid |
        [range(1; $summary.k+1) as $n | get("multi";$sid;$n).score - get("single";$sid;$n).score] |
        "  \($sid)  \(add / length)"),
      "Среднее \($summary.paired_score.mean_delta), 95% ДИ \($summary.paired_score.ci95)",
      (("single","multi") as $side | get($side;$id;$run) | episode)
    else empty end)
  end
