"""TinyStories -> uint16 GPT-2 token shards for the Gate 1 smoke test. Run inside Ubuntu:

  python -m data.prepare_tinystories --out ~/btc-data/bin/tinystories --train-tokens 100000000

Streams the train split until the token budget is met, plus the whole validation split. Every story is
followed by the GPT-2 end-of-text token (50256).
"""
import argparse
from pathlib import Path

import numpy as np

EOT = 50256


def write_shards(docs, encode, out_dir, max_tokens, shard_tokens=20_000_000):
    """Tokenize an iterable of strings into out_dir/00000.bin, ... Returns (tokens, documents)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    assert not list(out_dir.glob("*.bin")), f"{out_dir} already has shards: not overwriting"
    buf, n_buf, n_total, n_docs, shard = [], 0, 0, 0, 0

    def flush():
        nonlocal buf, n_buf, shard
        if n_buf:
            np.concatenate(buf).tofile(out_dir / f"{shard:05d}.bin")
            buf, n_buf, shard = [], 0, shard + 1

    for doc in docs:
        if n_total >= max_tokens:
            break
        ids = np.array(encode(doc) + [EOT], dtype=np.uint16)
        buf.append(ids)
        n_buf, n_total, n_docs = n_buf + len(ids), n_total + len(ids), n_docs + 1
        if n_buf >= shard_tokens:
            flush()
    flush()
    return n_total, n_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-tokens", type=int, default=100_000_000)
    ap.add_argument("--val-tokens", type=int, default=5_000_000)
    args = ap.parse_args()

    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode_ordinary(s)
    out = Path(args.out).expanduser()
    for split, name, limit in (("train", "train", args.train_tokens), ("validation", "val", args.val_tokens)):
        ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
        n, docs = write_shards((row["text"] for row in ds), encode, out / name, limit)
        print(f"{name}: {n:,} tokens from {docs:,} stories")


if __name__ == "__main__":
    main()
