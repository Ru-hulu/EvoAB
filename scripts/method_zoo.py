"""Generate or check the method tables in README.md and docs/guide.md."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal
from os.path import relpath
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evoab.recipe.methods import BUILTIN_ROOT, CARD_FILE, RECIPE_FILE, Method, list_methods  # noqa: E402

START = "<!-- method-zoo:start -->"
END = "<!-- method-zoo:end -->"
DOCUMENTS = ("README.md", "docs/guide.md")
HEADER = "| Method | Paradigm | Paper / project | Status | Benchmarks run | Best result |"
RESULT_COLUMNS = ("benchmark", "protocol", "model", "success", "tokens/episode", "cost/episode", "runs")


@dataclass(frozen=True)
class Result:
    benchmark: str
    success: Decimal

    @property
    def display(self) -> str:
        rate = format(self.success, "f")
        if "." in rate:
            rate = rate.rstrip("0").rstrip(".")
        return f"{self.benchmark} ({rate}%)"


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def _results(card: str, path: Path) -> list[Result]:
    headings = list(re.finditer(r"^## Results[ \t]*$", card, re.MULTILINE))
    if len(headings) != 1:
        raise ValueError(f"{path}: expected one '## Results' section")
    section = re.split(r"^#{1,2}\s", card[headings[0].end():], maxsplit=1, flags=re.MULTILINE)[0]
    table = [line.strip() for line in section.splitlines() if line.lstrip().startswith("|")]
    if (len(table) < 2 or any(not line.endswith("|") for line in table)
            or tuple(_cells(table[0])) != RESULT_COLUMNS
            or len(_cells(table[1])) != len(RESULT_COLUMNS)
            or not all(re.fullmatch(r":?-{3,}:?", field) for field in _cells(table[1]))):
        raise ValueError(f"{path}: Results needs the table columns {', '.join(RESULT_COLUMNS)}")

    results = []
    for line in table[2:]:
        fields = _cells(line)
        if len(fields) != len(RESULT_COLUMNS):
            raise ValueError(f"{path}: incomplete Results row: {line}")
        row = dict(zip(RESULT_COLUMNS, fields))
        rate = row["success"]
        if not row["benchmark"] or row["benchmark"] == "—" or not re.fullmatch(r"\d+(?:\.\d+)?%", rate):
            raise ValueError(f"{path}: every Results row needs a benchmark and a success percentage: {line}")
        success = Decimal(rate[:-1])
        if not 0 <= success <= 100:
            raise ValueError(f"{path}: success percentage out of range: {rate}")
        results.append(Result(row["benchmark"], success))
    return results


def _method_cells(method: Method) -> list[str]:
    root = method.root
    recipe = method.recipe
    assert root is not None
    required = {"status", "references"} - recipe.model_fields_set
    if required:
        raise ValueError(f"{root / RECIPE_FILE}: missing {', '.join(sorted(required))}")
    for name, role in recipe.roles.items():
        if "act" not in role.model_fields_set:
            raise ValueError(f"{root / RECIPE_FILE}: missing roles.{name}.act")

    card_path = root / CARD_FILE
    results = _results(card_path.read_text(encoding="utf-8"), card_path)
    acts = {act for role in recipe.roles.values() for act in role.act}
    paradigm = " + ".join(f"`{act}`" for act in ("tools", "code", "action") if act in acts)
    references = []
    for ref in recipe.references:
        if ref.kind not in {"paper", "project"}:
            continue
        url = urlsplit(ref.url)
        if not ref.title.strip() or url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"{root / RECIPE_FILE}: paper and project references need a title and HTTP(S) URL")
        title = " ".join(ref.title.split()).replace("|", r"\|").replace("[", r"\[").replace("]", r"\]")
        link = ref.url.replace("|", "%7C")
        references.append(f"[{title}](<{link}>)")
    results.sort(key=lambda result: result.benchmark)
    best = max(results, key=lambda result: result.success, default=None)
    return [
        paradigm,
        "<br>".join(references) or "—",
        recipe.status,
        ", ".join(sorted({result.benchmark for result in results})) or "—",
        best.display if best else "—",
    ]


def _replace_table(text: str, table: str, path: Path) -> str:
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{path}: expected one pair of method-zoo markers")
    before, _, rest = text.partition(START)
    if END not in rest:
        raise ValueError(f"{path}: method-zoo markers are out of order")
    return before + START + "\n\n" + table + "\n\n" + END + rest.partition(END)[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if either generated table is out of date")
    args = parser.parse_args()
    try:
        for card in sorted(BUILTIN_ROOT.glob(f"*/{CARD_FILE}")):
            if not card.with_name(RECIPE_FILE).is_file():
                raise ValueError(f"{card}: missing {RECIPE_FILE}")
        methods = list_methods(include_user=False)
        if not methods:
            raise ValueError(f"{BUILTIN_ROOT}: no methods found")

        entries = [(method, _method_cells(method)) for method in methods]
        updates = {}
        for name in DOCUMENTS:
            path = ROOT / name
            original = path.read_text(encoding="utf-8")
            rows = [HEADER, "|---|---|---|---|---|---|"]
            for method, cells in entries:
                card = Path(relpath(BUILTIN_ROOT / method.id / CARD_FILE, path.parent)).as_posix()
                rows.append("| " + " | ".join([f"[`{method.id}`]({card})", *cells]) + " |")
            table = "\n".join(rows)
            updated = _replace_table(original, table, path)
            if updated != original:
                updates[path] = updated

        if args.check and updates:
            for path in updates:
                print(f"{path.relative_to(ROOT)}: method table is out of date", file=sys.stderr)
            print("Run python scripts/method_zoo.py to regenerate.", file=sys.stderr)
            return 1
        for path, updated in updates.items():
            path.write_text(updated, encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"method zoo: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
