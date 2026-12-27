"""Compare retrieval recall and cited chunk IDs before and after paraphrasing."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/lab-5/metamorphic.json"
PAIRS = [
    ("G06", "Among Us", "In Among Us, which key do I press to report a dead body?"),
    ("G10", "Cyberpunk 2077", "How do I holster a weapon in Cyberpunk 2077 on Xbox?"),
    ("G28", "Minecraft", "In Minecraft, will going to bed each night prevent rainfall, "
     "and can water flowing straight down still irrigate my crops?"),
]


def compare_pair(name, original, paraphrase):
    def citations(result):
        return {ref["chunk_id"] for ref in result["reply"]["sources"]}

    a, b = citations(original), citations(paraphrase)
    union = a | b
    return dict(name=name, original=original, paraphrase=paraphrase,
                same_recall=original["recall"] == paraphrase["recall"],
                common_ids=sorted(a & b), union_ids=sorted(union),
                jaccard=len(a & b) / len(union) if union else None)


def run():
    from build_index import read
    from evaluate_rag import evaluate
    from hybrid_search import compare
    from rag import MODEL, COUNT, local_client

    gold = {case["id"]: case for case in read("tests/gold-set.jsonl")}
    cases = []
    for key, _, query in PAIRS:
        cases.extend([gold[key], dict(gold[key], query=query)])
    client = local_client()
    hits = compare([case["query"] for case in cases], k=5)
    results = [evaluate(case, row, client) for case, row in zip(cases, hits, strict=True)]
    pairs = [compare_pair(name, results[2*i], results[2*i+1])
             for i, (_, name, _) in enumerate(PAIRS)]
    data = dict(model=MODEL, context_size=COUNT, pairs=pairs)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    return data


def show(data):
    pairs = data["pairs"]
    print(f"RAG System | Lab 5 | Metamorphic tests | {data['model']}")
    print(f"{'Pair':21} {'Recall@5 (A -> B)':20} {'Shared/Union':15} Jaccard")
    print("-"*65)
    for p in pairs:
        a, b = p["original"], p["paraphrase"]
        recall = f"{a['recall']:.0%} -> {b['recall']:.0%}"
        overlap = f"{len(p['common_ids'])}/{len(p['union_ids'])}"
        score = "n/a" if p["jaccard"] is None else f"{p['jaccard']:.0%}"
        print(f"{a['id']} {p['name']:17} {recall:20} {overlap:15} {score}")
    print("A = original, B = paraphrase | Overlap uses cited chunk IDs")
    unchanged = sum(p["same_recall"] for p in pairs)
    print(f"Unchanged Recall@5: {unchanged}/{len(pairs)} ({unchanged/len(pairs):.1%})")
    scores = [p["jaccard"] for p in pairs if p["jaccard"] is not None]
    print(f"Identical nonempty citation sets: {scores.count(1)}/{len(pairs)}")
    if scores:
        print(f"Mean citation Jaccard: {sum(scores)/len(scores):.1%} ({len(scores)} comparable pairs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Show saved results offline")
    if parser.parse_args().summary:
        if not OUTPUT.exists():
            parser.error("Run the tests first")
        show(json.loads(OUTPUT.read_text(encoding="utf8")))
    else:
        show(run())
