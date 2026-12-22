# Компенсация за простой облачного сервиса

Работаем из `project_multiagent/` на Python 3.11 или новее. Условия сравнения и ожидаемые решения описаны в [концепции](docs/concept.md).

В `my_project/env.py` рассчитываем скидку и проверяем состояние биллинга. В `agents.py` задаём права ролей, промпты и формат передачи данных. Первая строка каждой инструкции должна содержать задачу роли. После ответа инструментов `TaskReminder` повторяет её в диалоге. В `tools.py` проверяем основания для начисления. Не передаём следующей роли письмо клиента и не принимаем сумму или получателя от модели.

В `my_project/knowledge.py` загружаем [условия обслуживания](my_project/sla.pdf) и [инструкцию поддержки](my_project/support.md). В обоих документах указываем дату редакции и нумеруем разделы. Поиск возвращает имя файла, номер пункта, месяц редакции, заголовок, текст и `rule_id`. При изменении нумерации проверяем `DOCUMENTS`, при изменении порогов сверяем расчёт в `env.py`.

В `tests/test_sla.py` используем оба документа. Только ответы модели задаём через `FakeLLM`. Пример состояния для `ScenarioSpec` приведён в функции `run`. Поле `expected` содержит ожидаемый статус и сумму новой скидки в копейках. При вызове `reset` удаляем его из состояния заявки.

## Проверка

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
```

После заполнения `scenarios.py` и `run_eval.py` проверяем оба режима без обращения к модели.

```bash
python -m my_project.run_eval --out runs/preview --k 2
python tools/verify_project.py --runs runs/preview --skip-freeze-check
```

## Итоговое сравнение

До запуска фиксируем код, тесты, сценарии и концепцию в Git по [заданию](задание_проект.md). Хэш коммита сохраняем в `report/FREEZE_REF`. Проверяем, что в Git попали оба документа, `CLAUDE.md` и `requirements.txt` с зависимостью `pypdf`. Ключи, кэш и каталог `runs/` оставляем вне репозитория. Не выводим содержимое `.env`.

Для итоговой серии нужен пакет `desk` рядом с проектом и доступ к `deepseek-flash`. Параметры подключения задаём в окружении или локальном файле `project_multiagent/.env`. Адаптер курса отключает кэш ответов. Запускаем серию, только если `git diff` не показывает изменений и в проверяемых каталогах нет новых исходников.

```bash
export LLM_MODEL=deepseek-flash
export LLM_EXTRA_BODY='{"thinking":{"type":"disabled"}}'
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
FREEZE_REF=$(cat report/FREEZE_REF)
git diff --exit-code "$FREEZE_REF" -- framework/ my_project/ tests/ tools/ docs/concept.md CLAUDE.md requirements.txt
git status --short --untracked-files=all -- framework/ my_project/ tests/ tools/ docs/concept.md CLAUDE.md requirements.txt
```

```bash
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref "$FREEZE_REF" --json > report/verify_project.json
```

При сбое шлюза записываем причину и повторяем всю серию на том же коммите. Сохраняем оба трейса и сводку отдельно от Git. Проверяем код возврата и поле `ok` в каждом из пяти разделов `report/verify_project.json`.
