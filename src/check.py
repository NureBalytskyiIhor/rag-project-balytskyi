"""Verify exported JSONL without network access."""
from collections import defaultdict
from pathlib import Path
import json
import re

root=Path(__file__).resolve().parents[1]
def rows(name):
    with (root/"data"/name).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]

def check():
    docs=rows("documents.jsonl")
    chunks=rows("chunks.jsonl")
    assert len({d["doc_id"] for d in docs})==len(docs)
    assert len({c["chunk_id"] for c in chunks})==len(chunks)
    groups=defaultdict(list)
    for c in chunks:
        groups[c["doc_id"]].append(c)
    assert set(groups)=={d["doc_id"] for d in docs}
    for d in docs:
        assert len(d["text"])>=100 and not re.search(r"</?(?:p|div|a|img|br|span|li|table)\b[^>]*>", d["text"])
        for k in ("question","answer"):
            assert d[k]["license"]=="CC BY-SA 4.0" and d[k]["url"]
        restored=[]
        for n,c in enumerate(groups[d["doc_id"]],1):
            assert n==c["chunk_no"] and c["chunk_id"]==f'{d["doc_id"]}-{n:03d}'
            words=c["text"].split()
            assert 0<len(words)<=200
            if n>1:
                assert len(words)>30 and restored[-30:]==words[:30]
            restored.extend(words[30:] if n>1 else words)
        assert restored==d["text"].split()
    print(f"PASS | {len(docs)} documents | {len(chunks)} chunks | IDs, licenses, overlap, reconstruction")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check()
