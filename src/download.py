"""Download Arqade pairs. Cache API responses locally for offline reruns."""
from pathlib import Path
import json
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CFG = json.loads((ROOT / "config/design.json").read_text(encoding="utf8"))

def fetch(name, endpoint, **params):
    path = RAW / (name + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    for attempt in range(4):
        try:
            r = requests.get("https://api.stackexchange.com/2.3/" + endpoint,
                             params=dict(site=CFG["site"], pagesize=100,
                                         filter="withbody", **params), timeout=45)
            r.raise_for_status()
            result = r.json()
            break
        except requests.RequestException:
            if attempt == 3 or ('r' in locals() and r.status_code in (400, 403)):
                raise
            time.sleep(5 * (attempt+1))
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    time.sleep(result.get("backoff", 0) + 0.5)
    return result

def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for page in range(1, 16):
        data = fetch(f"q{page:02}", "search/advanced", sort="votes", accepted="true",
                     fromdate=1546300800, todate=1767225599, page=page)
        ids = [str(q["accepted_answer_id"]) for q in data["items"] if "accepted_answer_id" in q]
        if ids:
            ans = fetch(f"a{page:02}", "answers/" + ";".join(ids))
            print(page, len(ids), len(ans["items"]), flush=True)
        if not data["has_more"]:
            break

if __name__ == "__main__":
    download()
