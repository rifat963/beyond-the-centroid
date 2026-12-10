"""FineWeb-Edu sample-10BT -> URL-hash split -> uint16 GPT-2 shards (CLAUDE.md section 2). Run inside Ubuntu:

  python -m data.prepare_fineweb_edu download --raw ~/btc-data/raw/fineweb-edu
  python -m data.prepare_fineweb_edu build    --raw ~/btc-data/raw/fineweb-edu --out ~/btc-data/bin/fineweb-edu

download: fetches the parquet shards of HuggingFaceFW/fineweb-edu, sample/10BT (about 28.5 GB), resumable. Raw files are kept.
build:    1. Every document goes to a split by a hash of its URL: 0.1% val, 0.1% test, 30% train, the rest unused.
             The same URL always lands in the same split.
          2. Near-duplicate filter: a train document is dropped if its normalized text equals a val/test document, or if at
             least half of its long lines (>= 100 characters after normalizing) appear in val/test. This catches copies and
             mirrors; it is not a full fuzzy (MinHash) dedup.
          3. Train documents go to 64 buckets by a second hash, and the documents inside each bucket are shuffled, so every
             shard mixes all crawls and a smaller token budget is not drawn from one or two crawls.
          Output: train/*.bin (64 shards), val/00000.bin, test/00000.bin, val.jsonl and test.jsonl (raw text, for the entropy
          buckets), stats.json. Every document ends with the GPT-2 end-of-text token (50256).
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np

REPO, PATTERN = "HuggingFaceFW/fineweb-edu", "sample/10BT/*.parquet"
EOT, N_BUCKETS, MOD = 50256, 64, 100_000
VAL_END, TEST_END, TRAIN_END = 100, 200, 30_200  # out of MOD: 0.1% val, 0.1% test, 30% train
LONG_LINE = 100


def split_of(url):
    h = int.from_bytes(hashlib.sha1(url.encode("utf-8")).digest()[:8], "big")
    r = h % MOD
    name = "val" if r < VAL_END else "test" if r < TEST_END else "train" if r < TRAIN_END else None
    return name, (h // MOD) % N_BUCKETS


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def h64(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def long_lines(text):
    return [h64(n) for n in (norm(line) for line in text.splitlines()) if len(n) >= LONG_LINE]


def download(raw):
    from huggingface_hub import snapshot_download
    raw.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(REPO, repo_type="dataset", allow_patterns=[PATTERN], local_dir=raw, max_workers=4)
    files = sorted(Path(path).glob(PATTERN))
    print(f"{len(files)} parquet files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {raw}")


def rows(files, columns):
    import pyarrow.parquet as pq
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8192, columns=columns):
            yield f.name, batch.to_pydict()


def build(raw, out, seed=0, limit_files=None):
    # Use the local GPT-2 vocabulary (ENV.md); without this tiktoken downloads it and hangs when offline
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.expanduser("~/btc-data/tiktoken"))
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    files = sorted(raw.glob(PATTERN))[:limit_files]
    assert files, f"no parquet files under {raw}"
    out.mkdir(parents=True, exist_ok=True)
    assert not list(out.rglob("*.bin")), f"{out} already has shards: not overwriting"
    t0, stats = time.time(), {"files": [f.name for f in files], "seed": seed}

    # Pass 1: val and test documents, and the hashes the train filter needs
    held = {"val": [], "test": []}
    full_hashes, line_hashes = set(), set()
    for _, b in rows(files, ["url", "text"]):
        for url, text in zip(b["url"], b["text"]):
            s, _ = split_of(url)
            if s in held:
                held[s].append({"url": url, "text": text})
                full_hashes.add(h64(norm(text)))
                line_hashes.update(long_lines(text))
    for s, docs in held.items():
        with open(out / f"{s}.jsonl", "w") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"id": i, **d}) + "\n")
        ids = enc.encode_ordinary_batch([d["text"] for d in docs], num_threads=16)
        (out / s).mkdir(exist_ok=True)
        arr = np.concatenate([np.array(x + [EOT], dtype=np.uint16) for x in ids])
        arr.tofile(out / s / "00000.bin")
        stats[s] = {"docs": len(docs), "tokens": int(arr.size)}
        print(f"{s}: {len(docs):,} docs, {arr.size:,} tokens ({time.time() - t0:.0f} s)", flush=True)

    # Pass 2: train documents -> filter -> tokenize -> buckets (kept in RAM, about 6 GB for 3B tokens)
    buckets = [[] for _ in range(N_BUCKETS)]
    n_seen = n_full = n_lines = n_tok = 0
    for fname, b in rows(files, ["url", "text"]):
        keep, where = [], []
        for url, text in zip(b["url"], b["text"]):
            s, bucket = split_of(url)
            if s != "train":
                continue
            n_seen += 1
            if h64(norm(text)) in full_hashes:
                n_full += 1
                continue
            ll = long_lines(text)
            if ll and sum(x in line_hashes for x in ll) >= 0.5 * len(ll):
                n_lines += 1
                continue
            keep.append(text)
            where.append(bucket)
        for ids, bucket in zip(enc.encode_ordinary_batch(keep, num_threads=16), where):
            buckets[bucket].append(np.array(ids + [EOT], dtype=np.uint16))
            n_tok += len(ids) + 1
        print(f"\r{fname}: train docs {n_seen:,}, dropped {n_full:,} exact + {n_lines:,} line-overlap, "
              f"{n_tok / 1e9:.2f}B tokens ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    (out / "train").mkdir(exist_ok=True)
    rng = random.Random(seed)
    for i, docs in enumerate(buckets):
        rng.shuffle(docs)
        np.concatenate(docs).tofile(out / "train" / f"{i:05d}.bin")
    stats["train"] = {"docs_seen": n_seen, "dropped_exact": n_full, "dropped_line_overlap": n_lines,
                      "docs": n_seen - n_full - n_lines, "tokens": n_tok}
    stats["seconds"] = round(time.time() - t0)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["train"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "build"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out")
    ap.add_argument("--limit-files", type=int, help="test on the first N parquet files only")
    a = ap.parse_args()
    raw = Path(a.raw).expanduser()
    if a.cmd == "download":
        download(raw)
    else:
        build(raw, Path(a.out).expanduser(), limit_files=a.limit_files)


if __name__ == "__main__":
    main()
