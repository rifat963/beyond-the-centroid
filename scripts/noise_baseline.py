"""Calibrated-noise baseline (PREREG Amendment 10): A1 point prediction + Gaussian noise fitted on val, scored on test.
Run in Ubuntu from the project root:  python -m scripts.noise_baseline runs/sgrid_S_A1_* --out ~/btc-data/entropy
Writes noise_baseline.json next to the decile tables (never overwrites entropy_table*.json)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

import eval.entropy_buckets as eb
from eval.scores import energy_score, target_scale


@torch.no_grad()
def predictions(run, jsonl):
    """{doc_id: (yhat, z)} on the first N_DOCS of jsonl, same windows and positions as the decile eval."""
    from model.ema import EMATarget
    from model.gpt import GPT, config_for
    from model.heads import build_head
    c = yaml.safe_load((run / "config.yaml").read_text())
    assert c["arm"] == "A1"
    s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
    net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"]))
    net.load_state_dict(s["net"])
    ema = EMATarget(net)
    ema.load_state_dict(s["ema"])
    head = build_head("A1", net.config.d_model, K=c["K"], hidden=c.get("head_hidden"))
    head.load_state_dict(s["head"])
    net, ema, head = net.cuda().eval(), ema.cuda(), head.cuda().eval()
    eb.TEST_JSONL = jsonl
    out = {}
    for doc_id, toks, _, _ in eb.windows():
        x = torch.tensor([toks], device="cuda")
        ts = torch.from_numpy(eb.positions(len(toks))).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = net(x)[0, ts]
        out[doc_id] = (head.mean(h.float()), ema.span_only(x, ts, eb.K)[0].float())
    return out, c["seed"]


def noisy_energy(yhat, z, sigma, chunk=50_000):
    """Energy score of 16 samples yhat + sigma * eps (sigma scalar or (D,)), (P,)."""
    return torch.cat([energy_score(y + sigma * torch.randn(eb.N_SAMPLES, *y.shape, device=y.device), zz)
                      for y, zz in zip(yhat.split(chunk), z.split(chunk))])


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 1]).expanduser()
    runs = [Path(r) for r in sys.argv[1:sys.argv.index("--out")]]
    ref, _ = eb.reference(out)
    span = np.concatenate([ref[d][1][ref[d][0]] for d in ref])
    edges = np.quantile(span, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, span, side="right") - 1, 0, 9)
    result = {"edges": edges.tolist(), "runs": []}
    for run in runs:
        torch.manual_seed(0)
        val, seed = predictions(run, "~/btc-data/bin/fineweb-edu/val.jsonl")
        r = torch.cat([z - y for y, z in val.values()])
        yv, zv = torch.cat([v[0] for v in val.values()]), torch.cat([v[1] for v in val.values()])
        iso = r.square().mean().sqrt()
        diag = r.square().mean(0).sqrt()
        grid = np.round(np.arange(0.5, 1.5001, 0.05), 2)
        val_es = [float(noisy_energy(yv, zv, m * iso).mean()) for m in grid]
        best = float(grid[int(np.argmin(val_es))])
        sig = {"point": None, "iso_mle": iso, "diag_mle": diag, "iso_es_opt": best * iso}
        test, _ = predictions(run, eb.TEST_JSONL_DEFAULT)
        sc = float(target_scale(torch.cat([v[1] for v in test.values()])))
        row = {"run": str(run), "seed": seed, "s": sc, "iso_sigma_over_s": float(iso) / sc,
               "es_opt_multiplier": best, "val_es_curve": dict(zip(grid.tolist(), val_es))}
        for name, sg in sig.items():
            per = []
            for d in ref:  # same document order and kept mask as the decile table
                y, z = test[d]
                e = (y - z).norm(dim=-1) if sg is None else noisy_energy(y, z, sg)
                per.append(e.cpu().numpy()[ref[d][0]])
            v = np.concatenate(per) / sc
            row[name] = [float(v[dec == i].mean()) for i in range(10)]
            print(f"seed {seed} {name:10s} mean {np.mean(row[name]):.3f}  deciles {np.round(row[name], 3).tolist()}")
        print(f"seed {seed}: iso sigma/s = {row['iso_sigma_over_s']:.3f}, ES-optimal multiplier on val = {best}")
        result["runs"].append(row)
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "noise_baseline"  # --name after --out
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))


eb.TEST_JSONL_DEFAULT = eb.TEST_JSONL
if __name__ == "__main__":
    main()
