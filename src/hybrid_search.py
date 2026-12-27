"""Compare dense and lexical retrieval and combine ranked lists with RRF."""
import argparse
import json
import re
from collections import defaultdict
from textwrap import shorten

from rank_bm25 import BM25Okapi
from build_index import ROOT, read
from search import retrieve

CONFIG = json.loads((ROOT / "config/design.json").read_text(encoding="utf8"))


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


class LexicalIndex:
    def __init__(self):
        self.rows = read("data/chunks.jsonl")
        self.docs = {d["doc_id"]: d for d in read("data/documents.jsonl")}
        self.index = BM25Okapi([tokens(row["text"]) for row in self.rows])

    def search(self, query, k):
        scores = self.index.get_scores(tokens(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits = []
        for i in order[:k]:
            if scores[i] <= 0:
                break
            row = self.rows[i]
            doc = self.docs[row["doc_id"]]
            meta = dict(doc_id=row["doc_id"], chunk_no=row["chunk_no"], title=doc["title"],
                        question_url=doc["question"]["url"], answer_url=doc["answer"]["url"])
            hits.append(dict(chunk_id=row["chunk_id"], text=row["text"],
                             metadata=meta, score=float(scores[i])))
        return hits


def fuse(dense, lexical, k, constant=CONFIG["rrf_k"]):
    scores = defaultdict(float)
    hits = {}
    ranks = defaultdict(dict)
    for name, results in (("dense", dense), ("bm25", lexical)):
        for rank, hit in enumerate(results, 1):
            key = hit["chunk_id"]
            hits[key] = hit
            scores[key] += 1 / (constant + rank)
            ranks[key][name] = rank
    order = sorted(hits, key=lambda key: (-scores[key], key))
    return [dict(hits[key], score=scores[key], ranks=ranks[key]) for key in order[:k]]


def compare(queries, k=5, depth=20):
    if not 1 <= k <= depth:
        raise ValueError("Expected 1 <= k <= depth")
    lexical = LexicalIndex()
    dense_lists = retrieve(queries, depth)
    output = []
    for query, dense in zip(queries, dense_lists, strict=True):
        bm25 = lexical.search(query, depth)
        for hit in dense + bm25:
            meta = hit["metadata"]
            meta["tags"] = lexical.docs[meta["doc_id"]]["tags"]
        output.append(dict(query=query, dense=dense[:k], bm25=bm25[:k],
                           hybrid=fuse(dense, bm25, k)))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+")
    parser.add_argument("--rrf", action="store_true")
    parser.add_argument("--top", type=int, default=3, choices=range(1,21))
    args = parser.parse_args()
    for row in compare(args.query, args.top):
        print("GameGuide |", row["query"])
        for field, label in [("dense", "MiniLM | cosine"), ("bm25", "BM25 | lexical")]:
            print(label)
            for n, h in enumerate(row[field], 1):
                title = shorten(h["metadata"]["title"], width=65, placeholder="...")
                print(f"{n}. {h['chunk_id']}  {h['score']:7.4f}  {title}")
            if not row[field]:
                print("No keyword matches")
        if args.rrf:
            print(f"RRF | k={CONFIG['rrf_k']} | candidate depth=20")
            for n,h in enumerate(row["hybrid"], 1):
                ranks=h["ranks"]
                print(f"{n}. {h['chunk_id']}  {h['score']:.6f}  "
                      f"MiniLM #{ranks.get('dense','-')}  BM25 #{ranks.get('bm25','-')}")


if __name__ == "__main__":
    main()

