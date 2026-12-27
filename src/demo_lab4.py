"""Reproduce the seven demonstration queries for Lab 4."""
import argparse
import json
from build_index import ROOT
from rag import local_client, generate, COUNT, MODEL
from hybrid_search import compare

QUESTIONS = [
    "Why do red enemies turn into stronger blue and silver variants in Breath of the Wild?",
    "What are the keyboard shortcuts for killing and reporting in Among Us?",
    "How do I open the chests with eyes in Hogwarts Legacy?",
    "How can I pause the game in Stardew Valley multiplayer?",
    "How can I put away my gun on Xbox in Cyberpunk 2077?",
    "Can I breed tropical fish in Minecraft?",
    "How do I bake a chocolate cake at home?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="Omit Arqade tags from the context")
    args = parser.parse_args()
    client = local_client()
    results = []
    for row in compare(QUESTIONS, k=5):
        reply = generate(client, row, use_tags=not args.baseline)
        ranks = {method: [dict(chunk_id=h["chunk_id"], score=h["score"],
                              title=h["metadata"]["title"]) for h in row[method]]
                 for method in ("dense","bm25","hybrid")}
        results.append(dict(**reply, retrieval=ranks))
        print(len(results), reply["status"], [s["number"] for s in reply["sources"]],
              reply["answer"], flush=True)
    path = ROOT / "reports/lab-4" / ("baseline.json" if args.baseline else "results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(model=MODEL, context_size=COUNT, results=results),
                               ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

