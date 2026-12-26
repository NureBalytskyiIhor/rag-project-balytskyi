"""Semantic retrieval over GameGuide. Run from the project root."""
import argparse
from textwrap import shorten
from build_index import NAME, MODEL, REV, encode, load_model, open_db, signature


def retrieve(queries, k=5):
    if not queries or any(not q.strip() for q in queries):
        raise ValueError("Expected non-empty queries")
    client = open_db()
    collection = client.get_collection(NAME, embedding_function=None)
    meta = collection.metadata
    if (meta["model"], meta["revision"], meta["corpus"]) != (MODEL, REV, signature()):
        raise RuntimeError("Index differs from the model or corpus. Run src/build_index.py")
    if not 1 <= k <= collection.count():
        raise ValueError("Invalid result count")
    vectors, _ = encode(load_model(), queries)
    data = collection.query(query_embeddings=vectors, n_results=k,
                            include=["documents", "metadatas", "distances"])
    return [[dict(chunk_id=key, score=1.0-distance, text=text, metadata=metadata)
             for key, distance, text, metadata in zip(*row)]
            for row in zip(*(data[field] for field in ("ids", "distances", "documents", "metadatas")))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="Quote each question separately")
    parser.add_argument("--full", action="store_true", help="Show complete chunks and sources")
    args = parser.parse_args()
    if any(not q.strip() for q in args.query):
        parser.error("Please enter a question")
    for query, hits in zip(args.query, retrieve(args.query)):
        print(f"GameGuide | Top 5 | cosine similarity\nQuery: {query}")
        for i, hit in enumerate(hits, 1):
            title = shorten(hit["metadata"]["title"], width=65, placeholder="...")
            print(f"{i}. {hit['chunk_id']}  {hit['score']:.4f}  {title}")
            if args.full:
                print(hit["text"], hit["metadata"]["answer_url"], sep="\n")
        if not args.full:
            print("Best match:", shorten(hits[0]["text"], width=165, placeholder="..."))


if __name__ == "__main__":
    main()
