"""Random graph walks with known successor sets (CLAUDE.md section 5).
regular_successors() is checked with plain Python; the rest is UNTESTED until Gate 0.

Token id = node id. From each node the walk moves to one of its b successors, chosen uniformly.

mode="regular" (default): every node has b distinct successors AND b incoming edges, no self-loops,
               so walks visit all nodes equally often at every b.
mode="random": b random successors per node. At b = 1 walks collapse onto a few nodes, so b also
               changes coverage. Kept for comparison only.
"""
import random

import torch


def regular_successors(n_nodes, b, seed):
    """List of n_nodes lists of b successors, made from b random permutations.

    Conflicts (self-loop or repeated successor) are removed by swapping with a random entry.
    """
    rng = random.Random(seed)
    used = [{i} for i in range(n_nodes)]  # i itself is forbidden: no self-loops
    succ = [[] for _ in range(n_nodes)]
    for _ in range(b):
        p = list(range(n_nodes))
        rng.shuffle(p)
        bad = [i for i in range(n_nodes) if p[i] in used[i]]
        while bad:
            i, j = bad[0], rng.randrange(n_nodes)
            if p[j] not in used[i] and p[i] not in used[j]:
                p[i], p[j] = p[j], p[i]
                bad = [x for x in bad if p[x] in used[x]]
        for i in range(n_nodes):
            succ[i].append(p[i])
            used[i].add(p[i])
    return succ


class GraphWalks:
    def __init__(self, b, n_nodes=512, graph_seed=0, mode="regular", device="cpu"):
        assert 1 <= b < n_nodes // 4 and mode in ("random", "regular")
        self.b, self.n_nodes, self.device = b, n_nodes, device
        if mode == "regular":
            succ = torch.tensor(regular_successors(n_nodes, b, graph_seed))
        else:
            g = torch.Generator().manual_seed(graph_seed)
            scores = torch.rand(n_nodes, n_nodes, generator=g)
            succ = scores.fill_diagonal_(-1.0).topk(b, dim=1).indices
        self.succ = succ.to(device)  # (n_nodes, b): true successor set of each node

    def sample(self, n_walks, length=128, seed=0):
        """(n_walks, length) token ids. Start nodes are uniform."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        node = torch.randint(self.n_nodes, (n_walks,), generator=g, device=self.device)
        out = [node]
        for _ in range(length - 1):
            edge = torch.randint(self.b, (n_walks,), generator=g, device=self.device)
            node = self.succ[node, edge]
            out.append(node)
        return torch.stack(out, dim=1)

    def mode_paths(self, k):
        """(n_nodes, b**k, k): every k-step continuation of every node, all equally likely."""
        paths = self.succ.unsqueeze(-1)  # (N, b, 1)
        for _ in range(k - 1):
            nxt = self.succ[paths[..., -1]]  # (N, M, b)
            head = paths.unsqueeze(2).expand(-1, -1, self.b, -1)
            paths = torch.cat([head, nxt.unsqueeze(-1)], dim=-1).flatten(1, 2)
        return paths
