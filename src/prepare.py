"""Build the GameGuide corpus from cached Arqade posts."""
import html
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from bs4 import BeautifulSoup
from download import CFG, ROOT, RAW

SIZE, OVERLAP = 200, 30
BLOCK = set("""game-identification gaming-history steam technical-issues terminology
hardware controllers nintendo-switch ps4 ps5 xbox-one pc origin epic-games-store
emulation mods minecraft-mods minecraft-commands windows-10 windows-11
backwards-compatibility game-recommendations game-design""".split())
DATA = ROOT / "data"
REPORT = ROOT / "reports/lab-2"

def read(prefix):
    for path in sorted(RAW.glob(prefix + "??.json")):
        yield from json.loads(path.read_text(encoding="utf8"))["items"]

def clean(body):
    soup = BeautifulSoup(body, "html.parser")
    for node in soup.select("script,style,img"):
        node.decompose()
    for cell in soup.select("td,th"):
        cell.insert_after(" | ")
    for node in soup.select("p,li,br,pre,blockquote,h1,h2,h3,tr"):
        node.insert_after(" ")
    return " ".join(soup.get_text().split())

def credit(post, kind):
    n = post[kind+"_id"]
    owner = post.get("owner", {})
    return dict(id=n, author=html.unescape(owner.get("display_name","[deleted]")),
                profile=owner.get("link"), url=f"https://gaming.stackexchange.com/{kind[0]}/{n}",
                license=post["content_license"],
                date=datetime.fromtimestamp(post["creation_date"],timezone.utc).date().isoformat())

def split(doc):
    words = doc["text"].split()
    start = 0
    for n in range(1, len(words)+1):
        yield dict(doc_id=doc["doc_id"], chunk_no=n, chunk_id=f'{doc["doc_id"]}-{n:03d}',
                   text=" ".join(words[start:start+SIZE]))
        if start+SIZE >= len(words):
            break
        start += SIZE-OVERLAP

def save(path, rows):
    with path.open("w",encoding="utf8",newline="\n") as f:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=f)

def build():
    REPORT.mkdir(parents=True, exist_ok=True)
    answers = {a["answer_id"]:a for a in read("a")}
    docs, seen = [], set()
    for q in read("q"):
        a = answers.get(q.get("accepted_answer_id"))
        if not a or not a["is_accepted"] or a["question_id"] != q["question_id"]:
            continue
        if any(p.get("content_license") != CFG["license"] for p in (q,a)):
            continue
        if BLOCK.intersection(q["tags"]) or q["question_id"] in seen:
            continue
        seen.add(q["question_id"])
        title=html.unescape(q["title"])
        text=" ".join(filter(None,[title,clean(q["body"]),clean(a["body"])]))
        if len(text)>=100:
            docs.append(dict(doc_id="gaming-"+str(q["question_id"]),title=title,
                             tags=q["tags"],question=credit(q,"question"),
                             answer=credit(a,"answer"),text=text))
        if len(seen)>=CFG["target_documents"]:
            break
    if not 500<=len(docs)<=10000:
        raise ValueError("Check download and selection")
    chunks=[c for d in docs for c in split(d)]
    lengths=[len(c["text"].split()) for c in chunks]
    counts=Counter(re.findall(r"[a-z]+(?:'[a-z]+)?"," ".join(d["text"] for d in docs).lower()))
    sample=random.Random(42).sample(docs,10)
    save(DATA/"documents.jsonl",docs)
    save(DATA/"chunks.jsonl",chunks)
    save(RAW/"sample.jsonl",sample)
    stats=dict(candidates=sum(1 for _ in read("q")),selected=len(seen),cleaned=len(docs),
               chunks=len(chunks),mean=round(sum(lengths)/len(lengths),2),top20=counts.most_common(20),
               sample=[d["doc_id"] for d in sample])
    (REPORT/"stats.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print("GameGuide | Lab 2 | Arqade | CC BY-SA 4.0")
    print(f"Candidates: {stats['candidates']} | Selected: {len(seen)} | Clean: {len(docs)}")
    print(f"Chunks: {len(chunks)} | Window: {SIZE} words | Overlap: {OVERLAP} (15%)")
    print(f"Mean length: {stats['mean']} words | Sample: 10 documents (seed 42)")
    print("Example:", docs[0]["title"])
    print("Output: data/documents.jsonl, data/chunks.jsonl")

if __name__=="__main__":
    build()

