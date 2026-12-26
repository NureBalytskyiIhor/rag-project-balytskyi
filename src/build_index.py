"""Build and verify the local GameGuide Chroma index."""
import argparse
import json
import os
from pathlib import Path
import hashlib

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index"
DB = INDEX / "chroma"
def open_db():
    # Use an ASCII relative path for the native Windows HNSW file API.
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the TRCSHI-Lab directory")
    return chromadb.PersistentClient(path="index/chroma")
MODEL = json.loads((ROOT/"config/design.json").read_text(encoding="utf8"))["embedding"]
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NAME = "gameguide"

def read(name):
    return [json.loads(line) for line in (ROOT/name).read_text(encoding="utf8").splitlines()]

def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    local = INDEX/"model"
    if (local/"model.safetensors").exists():
        return SentenceTransformer(str(local),device="cpu",local_files_only=True)
    return SentenceTransformer(MODEL,revision=REV,device="cpu")

def encode(model, texts):
    """Pool normalized segment embeddings, weighted by non-special token count."""
    import torch
    tok = model.tokenizer
    limit = model.max_seq_length - tok.num_special_tokens_to_add(pair=False)
    pieces = []
    long_count = 0
    for i, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        if not ids:
            raise ValueError(f"Empty input at {i}")
        long_count += len(ids)>limit
        count = (len(ids)+limit-1)//limit
        step = (len(ids)+count-1)//count
        for j in range(0,len(ids),step):
            part = ids[j:j+step]
            pieces.append((i,len(part),tok.build_inputs_with_special_tokens(part)))
    pieces.sort(key=lambda p:len(p[2]))
    result = np.zeros((len(texts),model.get_sentence_embedding_dimension()),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(pieces),32):
            batch = pieces[start:start+32]
            width = max(len(p[2]) for p in batch)
            assert width<=model.max_seq_length
            ids = torch.tensor([p+[tok.pad_token_id]*(width-len(p)) for _,_,p in batch])
            mask = torch.tensor([[1]*len(p)+[0]*(width-len(p)) for _,_,p in batch])
            vectors = model({"input_ids":ids,"attention_mask":mask})["sentence_embedding"].numpy()
            for (i,n,_),v in zip(batch,vectors):
                result[i] += n*v
    result /= np.linalg.norm(result,axis=1,keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError("Invalid embedding")
    return result,long_count

def signature():
    return hashlib.sha256(b''.join((ROOT/'data'/f).read_bytes() for f in ['documents.jsonl','chunks.jsonl'])).hexdigest()

def build():
    docs = {d['doc_id']:d for d in read('data/documents.jsonl')}
    chunks = read('data/chunks.jsonl')
    print("Encoding corpus on CPU ...",flush=True)
    model = load_model()
    vectors,long_count = encode(model,[c['text'] for c in chunks])
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX/"vectors.npy",vectors)
    client = open_db()
    if NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(NAME)
    col = client.create_collection(NAME,embedding_function=None,
        metadata=dict(corpus=signature(),model=MODEL,revision=REV,long_chunks=long_count),
        configuration={"hnsw":{"space":"cosine","sync_threshold":100}})
    for i in range(0,len(chunks),256):
        rows = chunks[i:i+256]
        meta = []
        for c in rows:
            d = docs[c['doc_id']]
            meta.append(dict(doc_id=c['doc_id'],chunk_no=c['chunk_no'],title=d['title'],
                             question_url=d['question']['url'],answer_url=d['answer']['url']))
        col.add(ids=[c['chunk_id'] for c in rows],embeddings=vectors[i:i+len(rows)],
                documents=[c['text'] for c in rows],metadatas=meta)
    if col.count()!=len(chunks):
        raise RuntimeError("Incomplete index")

def verify():
    client = open_db()
    col = client.get_collection(NAME,embedding_function=None)
    chunks = {c['chunk_id']:c for c in read('data/chunks.jsonl')}
    docs = {d['doc_id']:d for d in read('data/documents.jsonl')}
    rows = col.get(include=['embeddings','documents','metadatas'])
    if col.metadata['corpus']!=signature() or set(rows['ids'])!=set(chunks):
        raise ValueError("Corpus mismatch")
    for key, text, meta in zip(rows['ids'],rows['documents'],rows['metadatas']):
        c=chunks[key]
        d=docs[c['doc_id']]
        if (text,meta['doc_id'],meta['chunk_no'],meta['answer_url'],meta['question_url'],meta['title']) != (
                c['text'],c['doc_id'],c['chunk_no'],d['answer']['url'],d['question']['url'],d['title']):
            raise ValueError(key)
    v=rows['embeddings']
    if v.shape!=(len(chunks),384) or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5):
        raise ValueError("Vector check failed")
    size=sum(p.stat().st_size for p in DB.rglob('*') if p.is_file())
    print("GameGuide | Lab 3 | Chroma | cosine")
    print("Model:",col.metadata['model'])
    print(f"Documents: {len(docs)} | Vectors: {len(v)} | Dimensions: {v.shape[1]}")
    print(f"Long chunks encoded in parts: {col.metadata['long_chunks']}")
    print(f"Index: index/chroma | Disk size: {size/1024**2:.2f} MiB")
    print("PASS | IDs, text, metadata and vector norms")

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',help='Verify existing index without rebuilding')
    if not parser.parse_args().check:
        build()
    verify()

