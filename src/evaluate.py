"""Score the persisted index and compare search depth on a temporary HNSW graph."""
import json
import numpy as np
from build_index import (ROOT, NAME, MODEL, REV, chromadb, open_db, read,
                         signature, load_model, encode)


def score(label, rankings, cases):
    details = []
    for case, ids in zip(cases, rankings, strict=True):
        target = case["chunk_id"]
        rank = ids.index(target) + 1 if target in ids else None
        details.append({**case, "rank_in_top10": rank, "top10": ids})
    result = {"method": label}
    for k in (5, 10):
        hits = sum(target["chunk_id"] in row[:k]
                   for target, row in zip(cases, rankings, strict=True))
        result[f"hits@{k}"] = hits
        result[f"recall@{k}"] = hits / len(cases)
    print(f"{label:<21}" + "".join(
        f"{result[f'hits@{k}']:2}/{len(cases)}  {result[f'recall@{k}']:6.2%}    " for k in (5,10)))
    result["queries"] = details
    return result


def main():
    cases = read("tests/eval-set.jsonl")
    queries = [c["query"].strip() for c in cases]
    if not 15 <= len(cases) <= 25 or not all(queries) or len(set(queries)) != len(cases):
        raise ValueError("Expected 15-25 distinct questions")
    client = open_db()
    col = client.get_collection(NAME, embedding_function=None)
    meta = col.metadata
    if (meta["model"], meta["revision"], meta["corpus"]) != (MODEL, REV, signature()):
        raise ValueError("Rebuild index before evaluation")
    data = col.get(include=["embeddings"])
    ids, matrix = data["ids"], data["embeddings"]
    if set(ids) != {row["chunk_id"] for row in read("data/chunks.jsonl")}:
        raise ValueError("Incomplete index")
    if {c["chunk_id"] for c in cases} - set(ids):
        raise ValueError("Unknown reference chunk")
    vectors, _ = encode(load_model(), queries)
    def rank(collection):
        return collection.query(query_embeddings=vectors, n_results=10, include=[])["ids"]

    print(f"GameGuide | Lab 3 | {len(cases)} queries | {len(ids)} chunks | cosine")
    print("Method               Recall@5          Recall@10")
    default = col.configuration["hnsw"]["ef_search"]
    results = [score(f"Index ef={default}", rank(col), cases)]
    # Vary only ef_search on the same in-memory graph. Leave the disk index untouched.
    temp = chromadb.EphemeralClient()
    trial = temp.create_collection("lab3-trial", embedding_function=None,
        configuration={"hnsw": {"space":"cosine", "num_threads":1, "batch_size":50}})
    try:
        trial.add(ids=ids, embeddings=matrix)
        for ef in [10, 30, 100, 200]:
            trial.modify(configuration={"hnsw":{"ef_search":ef}})
            if trial.configuration["hnsw"]["ef_search"] != ef:
                raise RuntimeError("Search depth not applied")
            results.append(score(f"Trial ef={ef}", rank(trial), cases))
    finally:
        temp.delete_collection("lab3-trial")
    scores = vectors @ matrix.T
    exact = [[ids[i] for i in row] for row in np.argsort(-scores, axis=1)[:, :10]]
    results.append(score("Exact cosine", exact, cases))
    path = ROOT / "reports/lab-3/metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(model=MODEL,revision=REV,corpus=signature(),
        queries=len(cases),chunks=len(ids),results=results),indent=2,ensure_ascii=False),encoding="utf8")
    print("Saved: reports/lab-3/metrics.json")


if __name__ == "__main__":
    main()
