"""Re-score the b=8 final checkpoints in the paper without retraining.

From the project root, run python -m scripts.audit_mode_coverage in the CUDA environment.
"""

import json
from pathlib import Path

import torch
import yaml

from data.synthetic_graph import GraphWalks
from model.ema import EMATarget
from model.gpt import GPT, config_for
from model.heads import build_head

WALK_SEED = 10_000
SAMPLE_SEED = 389
SAMPLES = 64
RADIUS = 0.25


@torch.no_grad()
def score(run):
    config = yaml.safe_load((run / "config.yaml").read_text())
    state = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True, mmap=True)
    assert state["step"] == config["max_steps"] == 30_000
    assert config["b"] == 8 and config["k"] == 1

    net = GPT(config_for(config["size"], config["vocab_size"], config["block_size"]))
    net.load_state_dict(state["net"])
    net.cuda().eval()
    ema = EMATarget(net).cuda()
    ema.load_state_dict(state["ema"])
    head = build_head(
        config["arm"], net.config.d_model, K=config["K"], hidden=config.get("head_hidden"),
        flow_ctx=config.get("flow_ctx", 256), flow_hidden=config.get("flow_hidden", 512),
        euler_steps=config.get("euler_steps", 16),
    ).cuda().eval()
    head.load_state_dict(state["head"])

    graph = GraphWalks(config["b"], graph_seed=config["graph_seed"],
                       mode=config["graph_mode"], device="cuda")
    length = config["block_size"]
    walks = graph.sample(64, length, seed=WALK_SEED)
    positions = torch.randperm(length - 1, generator=torch.Generator().manual_seed(WALK_SEED))[:16].cuda()
    torch.manual_seed(SAMPLE_SEED)
    features = net(walks)[:, positions].flatten(0, 1)
    modes = ema.encode_spans(graph.mode_paths(1))[walks[:, positions].flatten()]
    distances = torch.cdist(modes, modes)
    diagonal = torch.eye(config["b"], dtype=torch.bool, device="cuda")
    radii = RADIUS * distances.masked_fill(diagonal, float("inf")).amin((1, 2))

    metrics = []
    for h, m, r in zip(features.split(256), modes.split(256), radii.split(256)):
        draws = head.sample(h, SAMPLES).transpose(0, 1)
        hit = torch.cdist(m, draws) < r[:, None, None]
        frequency = hit.float().mean(-1)
        outside = 1 - frequency.sum(-1)
        tv = 0.5 * ((frequency - 1 / config["b"]).abs().sum(-1) + outside)
        metrics.append(torch.stack([hit.any(-1).float().mean(), hit.any(1).float().mean(), tv.mean()]))
    coverage, mass, tv = torch.stack(metrics).mean(0).tolist()
    return dict(run=run.name, seed=config["seed"], step=state["step"], coverage=coverage,
                in_mode_fraction=mass, empirical_tv=tv)


def main():
    torch.set_float32_matmul_precision("high")
    groups = {}
    for phase, arms in (("h2b", ("A1", "A2", "A3K64", "A4")), ("e1b", ("A3K64", "A4"))):
        for arm in arms:
            runs = sorted(p for p in Path("runs").glob(f"{phase}-b8-k1_S_{arm}_*") if (p / "DONE").exists())
            rows = [score(run) for run in runs]
            assert sorted(row["seed"] for row in rows) == list(range(5)), (phase, arm)
            groups[f"{phase}_{arm}"] = rows
            print(f"{phase} {arm}: scored {len(rows)} final checkpoints", flush=True)
    result = dict(sample_seed=SAMPLE_SEED, walk_seed=WALK_SEED, samples=SAMPLES,
                  radius_fraction=RADIUS, groups=groups)
    path = Path("paper/figures/data/synthetic_sample_mass.json")
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
