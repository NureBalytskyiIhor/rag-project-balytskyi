"""Evaluate the unmodified Lab 4 pipeline. Use --summary to replay saved metrics."""
import argparse
import json
from statistics import mean

from build_index import ROOT, read
from hybrid_search import compare
from rag import COUNT, MODEL, generate, local_client

OUTPUT = ROOT / "reports/lab-5/evaluation.json"


def evaluate(case, row, client):
    top = [hit["chunk_id"] for hit in row["hybrid"]]
    expected = set(case["expected_chunk_ids"])
    reply = generate(client, row)
    refs = reply["sources"]
    answered = reply["status"] == "answered"
    valid = answered and bool(refs) and all(
        1 <= ref["number"] <= COUNT and top[ref["number"]-1] == ref["chunk_id"]
        for ref in refs
    )
    return dict(**case, top5=top, reply=reply,
                recall=len(expected.intersection(top))/len(expected) if expected else None,
                valid_citations=valid,
                correct_refusal=reply["status"] == "insufficient_context" if not expected else None)


def summary(rows):
    positive = [r for r in rows if r["expected_chunk_ids"]]
    negative = [r for r in rows if not r["expected_chunk_ids"]]
    answered = [r for r in rows if r["reply"]["status"] == "answered"]
    complex_rows = [r for r in positive if r["category"] == "complex"]
    return dict(recall_at_5=mean(r["recall"] for r in positive),
                positive=len(positive), answered=len(answered),
                valid=sum(r["valid_citations"] for r in answered),
                refused=sum(r["correct_refusal"] for r in negative), negative=len(negative),
                both_found=sum(r["recall"] == 1 for r in complex_rows),
                complex=len(complex_rows),
                invalid=sum(r["reply"]["status"] == "invalid_output" for r in rows))


def show(data):
    s = summary(data["results"])
    print(f"RAG System | Lab 5 | {data['model']} | {len(data['results'])} queries")
    print("MiniLM + BM25 + RRF | top 5 retrieved |", data["context_size"], "sent to model")
    print("-" * 65)
    print(f"Mean Recall@5 (in-domain)       {s['recall_at_5']:7.2%}   ({s['positive']} queries)")
    for label, num, den in [
        ("Both sources in top 5", "both_found", "complex"),
        ("Valid citations among answers", "valid", "answered"),
        ("Correct out-of-domain refusals", "refused", "negative")]:
        ratio = f"{s[num]/s[den]:7.2%}" if s[den] else "    n/a"
        print(f"{label:31} {ratio}   ({s[num]}/{s[den]})")
    for category in ("simple", "complex"):
        group = [r for r in data["results"] if r["category"] == category]
        answers = sum(r["reply"]["status"] == "answered" for r in group)
        print(f"{category.capitalize() + ' queries answered':31} {answers:2}/{len(group)}")
    print("Invalid outputs:", s["invalid"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    if parser.parse_args().summary:
        if not OUTPUT.exists():
            parser.error("Run the evaluation first")
        show(json.loads(OUTPUT.read_text(encoding="utf8")))
        return
    cases = read("tests/gold-set.jsonl")
    client = local_client()
    hits = compare([c["query"] for c in cases], k=5)
    results = []
    for case, row in zip(cases, hits, strict=True):
        result = evaluate(case, row, client)
        results.append(result)
        print(case["id"], result["reply"]["status"], flush=True)
    data = dict(model=MODEL, context_size=COUNT, metrics=summary(results), results=results)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    show(data)


if __name__ == "__main__":
    main()
