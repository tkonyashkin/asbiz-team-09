import re
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader

DOCUMENTS = {
    "sla.pdf": {"1": "virtual_machine", "2": "dedicated_host", "3": "calculation"},
    "support.md": {"1": "duplicate", "2": "incomplete_monitoring"},
}


def read_document(path: Path) -> str:
    if path.suffix == ".pdf":
        return "\n".join(page.extract_text() for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8").replace("## ", "")


def load_rules() -> dict[str, dict[str, str]]:
    rules = {}
    for filename, names in DOCUMENTS.items():
        text = read_document(Path(__file__).with_name(filename))
        date, content = text.split("Редакция от ", 1)[1].split("\n", 1)
        version = datetime.strptime(date.strip(), "%d.%m.%Y").strftime("%Y-%m")
        for section in re.split(r"(?m)^(?=\d+\. )", content)[1:]:
            heading, body = section.split("\n", 1)
            number, title = heading.split(". ", 1)
            name = names[number]
            rules[name] = {"rule_id": name, "source": filename, "section": number,
                           "version": version, "title": title, "text": body.strip()}
    return rules


RULES = load_rules()


def terms(text: str) -> set[str]:
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return {word[:5] for word in words if len(word) >= 3}


def search_policy(resource_type: str, period: str, query: str) -> list[dict[str, str]]:
    if resource_type not in ("virtual_machine", "dedicated_host"):
        return []

    words = terms(query)
    best = None
    best_score = 0
    for name in (resource_type, "duplicate", "incomplete_monitoring"):
        rule = RULES[name]
        if rule["version"] != period:
            continue
        score = 2 * len(words & terms(rule["title"])) + len(words & terms(rule["text"]))
        if score > best_score:
            best, best_score = rule, score

    if not best:
        return []
    if best["rule_id"] == resource_type:
        return [best, RULES["calculation"]]
    return [best]
