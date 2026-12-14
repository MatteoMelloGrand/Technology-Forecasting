"""
Download SHAB HR01 (new inscription) detail notices and extract
UID, dates, legal form and purpose.

Input : <private data folder>/shab_hr01_list.parquet   (from 01_company_analysis.ipynb, section F)
Output: <private data folder>/shab_hr01_details/chunk_XXXXX.parquet
        <private data folder>/shab_hr01_details/failed.txt

Safe to stop and restart: ids already saved are skipped.
Run from the repository root (takes several hours) with:
    nohup python notebooks/companies/shab_details.py > shab_details.log 2>&1 &
Check progress with:
    tail shab_details.log
"""
import os, re, time, glob
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from pathlib import Path   # private folder, same as the notebooks (never committed)
DATA = os.path.expanduser(os.environ.get("TMM_PRIVATE_DATA",
       str(Path(__file__).resolve().parents[2] / "big_data" / "companies"))).rstrip("/") + "/"
OUT_DIR = DATA + "shab_hr01_details/"
BASE = "https://www.shab.ch/api/v1/publications"
WORKERS = 4          # parallel requests; keep it low to be polite to the server
CHUNK = 2000         # save every CHUNK notices
PAUSE = 0.2          # seconds each worker waits between requests
RETRIES = 3

os.makedirs(OUT_DIR, exist_ok=True)
session = requests.Session()
UID_RE = re.compile(r"CHE-\d{3}\.\d{3}\.\d{3}")


def text(root, path):
    el = root.find(path)
    return el.text.strip() if el is not None and el.text else None


def fetch_one(pub_id):
    for attempt in range(RETRIES):
        try:
            r = session.get(f"{BASE}/{pub_id}/xml", timeout=60)
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                pub_text = text(root, "content/publicationText")
                uid = text(root, "content/commonsNew/company/uid")
                if uid is None and pub_text:          # fallback: UID inside the text
                    m = UID_RE.search(pub_text)
                    uid = m.group(0) if m else None
                time.sleep(PAUSE)
                return {
                    "id": pub_id,
                    "uid": uid.replace("-", "").replace(".", "") if uid else None,
                    "pub_date": text(root, "meta/publicationDate"),
                    "journal_date": text(root, "content/journalDate"),
                    "name": text(root, "content/commonsNew/company/name"),
                    "seat": text(root, "content/commonsNew/company/seat"),
                    "legal_form": text(root, "content/commonsNew/company/legalForm"),
                    "purpose": text(root, "content/commonsNew/purpose"),
                    "language": text(root, "meta/language"),
                    "registration": text(root, "content/transaction/registration"),
                    "publication_text": pub_text,
                }
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))        # server busy: back off
                continue
            return {"id": pub_id, "error": f"HTTP {r.status_code}"}
        except Exception as e:
            time.sleep(5 * (attempt + 1))
            last = repr(e)
    return {"id": pub_id, "error": last if 'last' in dir() else "retries exhausted"}


def main():
    ids = pd.read_parquet(DATA + "shab_hr01_list.parquet").id.drop_duplicates().tolist()
    done = set()
    for f in glob.glob(OUT_DIR + "chunk_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["id"]).id)
    todo = [i for i in ids if i not in done]
    print(f"total {len(ids)} | already done {len(done)} | to do {len(todo)}", flush=True)

    n_chunk = len(glob.glob(OUT_DIR + "chunk_*.parquet"))
    t0 = time.time()
    for start in range(0, len(todo), CHUNK):
        batch = todo[start:start + CHUNK]
        rows, failed = [], []
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for fut in as_completed([ex.submit(fetch_one, i) for i in batch]):
                row = fut.result()
                (failed if "error" in row else rows).append(row)
        if rows:
            pd.DataFrame(rows).to_parquet(f"{OUT_DIR}chunk_{n_chunk:05d}.parquet", index=False)
            n_chunk += 1
        if failed:
            with open(OUT_DIR + "failed.txt", "a") as fh:
                for row in failed:
                    fh.write(f"{row['id']}\t{row['error']}\n")
        done_now = start + len(batch)
        rate = done_now / (time.time() - t0)
        eta_h = (len(todo) - done_now) / rate / 3600
        print(f"{done_now}/{len(todo)} | ok {len(rows)} failed {len(failed)} "
              f"| {rate:.1f}/s | ETA {eta_h:.1f} h", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()