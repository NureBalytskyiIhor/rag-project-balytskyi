"""Lab 5: check the facts in answers, including paired questions."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/lab-5/behavioral.json"

# Each question must elicit the expected fact, not just a matching citation.
RULES = {
    "bamboo": r"\bbamboo\b",
    "R": r"\breport\w*\b.{0,40}\br\b|\br\b.{0,35}\breport\w*\b|^r[.!]?$",
    "milk": r"\bmilk\b",
    "Disillusionment": r"\bdisillusionment\b",
    "Y twice": r"\by\b",
    "Alt twice": r"\balt\b",
    "/pause": r"/pause\b",
    "/resume": r"/resume\b",
}
CASES = [
    ("Minimum", "Minecraft scaffolding", [
        ("G23", "bamboo")]),
    ("Minimum", "Among Us report key", [
        ("G06", "R")]),
    ("Invariance", "Minecraft poison", [
        ("G15", "milk"),
        ("In Minecraft, which drink removes poison from a poisonous potato?", "milk")]),
    ("Invariance", "Hogwarts eye chest", [
        ("G19", "Disillusionment"),
        ("How can I become invisible to a chest with an eye in Hogwarts Legacy?", "Disillusionment")]),
    ("Directional", "Cyberpunk Xbox vs PC", [
        ("G10", "Y twice"),
        ("How can I put away my gun on PC in Cyberpunk 2077?", "Alt twice")]),
    ("Directional", "Stardew pause vs resume", [
        ("Which command pauses Stardew Valley multiplayer?", "/pause"),
        ("Which command resumes Stardew Valley multiplayer?", "/resume")]),
]


def matches(reply, fact):
    text = reply["answer"].strip().lower()
    if reply["status"] != "answered" or not re.search(RULES[fact], text):
        return False
    if fact == "R" and re.search(r"\bq\b", text):
        return bool(re.search(r"\br\b.{0,16}\breport\w*\b", text)
                    or re.search(r"\bq\b.*\br\b.*kill.*report.*respectively", text))
    if fact.endswith(" twice"):
        key = fact.split()[0].lower()
        return bool(re.search(rf"\b(double[- ]?(tap|press)|press|tap)\s+(the\s+)?{key}\b"
                              rf".{{0,15}}\btwice\b|\bdouble[- ]?(tap|press)\s+(the\s+)?{key}\b", text))
    return True


def passed_case(kind, checks):
    if not all(c["passed"] for c in checks):
        return False
    if kind == "Directional":
        # An identical list of both controls doesn't demonstrate a change.
        return all(not matches(c["reply"], other["expected"])
                   for c, other in (checks, checks[::-1]))
    return True


def run():
    from build_index import read
    from hybrid_search import compare
    from rag import generate, local_client, MODEL
    gold = {x["id"]: x["query"] for x in read("tests/gold-set.jsonl")}
    queries = [gold.get(q, q) for _, _, group in CASES for q, _ in group]
    client = local_client()
    rows = iter(compare(queries, k=5))
    results = []
    for kind, name, group in CASES:
        checks = []
        for _, fact in group:
            row = next(rows)
            reply = generate(client, row)
            checks.append(dict(expected=fact, reply=reply, passed=matches(reply, fact),
                               top5=[hit["chunk_id"] for hit in row["hybrid"]]))
        results.append(dict(kind=kind, name=name, checks=checks,
                            passed=passed_case(kind, checks)))
    data = dict(model=MODEL, results=results)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return data


def show(data):
    rows = data["results"]
    print(f"RAG System | Lab 5 | Behavioral tests | {data['model']}")
    print(f"{'Type':13} {'Test':25} {'Expected':21} Result")
    print("-"*67)
    for row in rows:
        expected = " -> ".join(dict.fromkeys(c["expected"] for c in row["checks"]))
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{row['kind']:13} {row['name']:25} {expected:21} {status}")
    print(f"Passed: {sum(r['passed'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Read saved results offline")
    args = parser.parse_args()
    show(json.loads(OUTPUT.read_text(encoding="utf8")) if args.summary else run())
