"""Held-out perplexity of a finished (or checkpointed) run. Run inside Ubuntu from the project root:

  python -m eval.perplexity runs/<run> --data ~/btc-data/bin/fineweb-edu/test [--data ...] [--max-tokens 10000000]

--data is a folder of uint16 .bin shards (or one .bin file). Windows are non-overlapping, block_size + 1 tokens long,
taken in order from the start, so every arm and seed sees exactly the same tokens. Reports mean token loss (nats),
perplexity and the token count, and appends them to <run>/eval.jsonl. Use the test split only for reported numbers.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from model.gpt import GPT, config_for


def load_net(run, device):
    c = yaml.safe_load((run / "config.yaml").read_text())
    net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"]))
    s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(s["net"])
    return net.to(device).eval(), c, s["step"]


def shards(path):
    p = Path(path).expanduser()
    files = [p] if p.is_file() else sorted(p.glob("*.bin"))
    assert files, f"no .bin files at {p}"
    return [np.memmap(f, dtype=np.uint16, mode="r") for f in files]


@torch.no_grad()
def perplexity(net, data, block, batch=16, max_tokens=None, device="cuda"):
    total_loss, total_tok, rows = 0.0, 0, []

    def run(rows):
        x = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            h = net(x[:, :-1])
        logits = net.logits(h).float()
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()

    for shard in data:
        for start in range(0, len(shard) - block - 1, block + 1):
            rows.append(shard[start : start + block + 1])
            if len(rows) == batch:
                total_loss += run(rows); total_tok += batch * block; rows = []
                if max_tokens and total_tok >= max_tokens:
                    return total_loss / total_tok, total_tok
    if rows:
        total_loss += run(rows); total_tok += len(rows) * block
    return total_loss / total_tok, total_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    run = Path(a.run)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, c, step = load_net(run, device)
    for d in a.data:
        t = time.time()
        loss, n = perplexity(net, shards(d), c["block_size"], a.batch, a.max_tokens, device)
        r = {"event": "perplexity", "data": str(Path(d).expanduser()), "step": step, "loss": loss,
             "perplexity": math.exp(loss), "tokens": n, "seconds": round(time.time() - t, 1)}
        print(json.dumps(r))
        with open(run / "eval.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
