"""test_mdl.py — invariant checks for the MDL branch and bound (python test_mdl.py).

Runs a small search with loose quotas (so the tree has several feasible levels)
and checks, on every node:
  - every quota floor and the excess budget of its level are met,
  - its boxes are disjoint, non-empty, and their bounds select exactly their rows,
  - no box was dropped: every parent box contains >= 1 child box,
  - #boxes and the lower bound never decrease along a path; score >= LB,
  - children with no new bounds add nothing to sum gamma(#pred + 1);
and that pruning does not change the best score.
"""
import math

import numpy as np
import pandas as pd

import mdl


def small_problem(seed=0, n=600, n_desc=4):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((n, n_desc)), columns=[f"x{j}" for j in range(n_desc)])
    # target follows x0 (plus noise) and the query is bimodal, so matching it on
    # x0 needs two separate intervals -> nodes with several boxes
    df["y"] = 0.8 * df["x0"] + 0.2 * rng.random(n)
    # (+ a small uniform component so that no target bin has a zero quota; a zero
    # quota caps that bin at 0 for every eps)
    query = [("gaussian", {"loc": 0.25, "scale": 0.08}, 1.0),
             ("gaussian", {"loc": 0.75, "scale": 0.08}, 1.0),
             ("uniform", {"loc": 0.0, "scale": 1.0}, 0.6)]
    return mdl.prepare(df, "y", query, pct=0.3, max_bins=12)


def check_node(node, prep, quota="floor", hold_short=False, free_short=False,
               short_slack=False, lower_cap=None):
    X, ybin, b = prep["X"], prep["ybin"], prep["b"]
    counts = np.bincount(ybin[mdl.selected_rows(node.boxes)], minlength=len(b))
    budget = node.eps * prep["size"]
    if quota == "floor":
        assert np.all(counts >= b), "a quota floor is violated"
        assert (counts - b).sum() <= budget + 1e-6, "excess budget violated"
    elif quota == "upper":
        assert np.all(counts <= np.ceil(b * (1 + node.eps) + budget / len(b))), "upper side violated"
    else:
        pad = budget / len(b)
        eps_low = node.eps if lower_cap is None else min(node.eps, lower_cap)
        lower = np.maximum(0, np.floor(b * (1 - eps_low) - pad))
        if (hold_short or free_short or short_slack) and node.parent is not None:
            have = np.bincount(ybin[mdl.selected_rows(node.parent.boxes)], minlength=len(b))
            short = have < lower             # held at the parent's count, freed, or slackened
            held = have if hold_short else (0 if free_short else np.floor(have * (1 - node.eps)))
            lower = np.where(short, held, lower)
        assert np.all(counts >= lower), "band lower side violated"
        assert np.all(counts <= np.ceil(b * (1 + node.eps) + pad)), "band upper side violated"

    seen = set()
    for bx in node.boxes:
        assert len(bx.rows) > 0, "empty box"
        rows = set(bx.rows.tolist())
        assert not (rows & seen), "boxes overlap"
        seen |= rows
        assert np.array_equal(np.flatnonzero(bx.mask(X)), np.sort(bx.rows)), \
            "bounds do not select exactly the box's rows"

    assert node.score >= node.lb - 1e-9
    assert math.isclose(node.lb, mdl.structure_cost(node.boxes))

    parent = node.parent
    if parent is not None and parent.path:                     # not a child of the root
        assert len(node.boxes) >= len(parent.boxes), "box count decreased"
        assert node.lb >= parent.lb - 1e-9, "lower bound decreased"
        child_rows = [set(bx.rows.tolist()) for bx in node.boxes]
        for pb in parent.boxes:
            prow = set(pb.rows.tolist())
            inside = [cr for cr in child_rows if cr <= prow]
            assert inside, "a parent box was dropped"
        for bx in node.boxes:                                   # bounds only ever added
            pb = next(p for p in parent.boxes if set(bx.rows.tolist()) <= set(p.rows.tolist()))
            assert bx.n_preds() >= pb.n_preds()
            for c, bnd in pb.bounds.items():
                assert bx.bounds[c] == bnd


def test_gamma():
    assert [mdl.gamma_len(n) for n in (1, 2, 3, 4, 7, 8)] == [1, 3, 3, 5, 5, 7]


def test_invariants():
    prep = small_problem()
    nodes, stats = [], []
    # two starts: eps1 = 0.5 produces multi-box nodes, eps1 = 2 lets later levels
    # refine (add bounds); together they exercise every invariant
    for eps1 in (0.5, 2.0):
        best, st = mdl.search(prep, eps1=eps1, max_bins=12, max_depth=3, record=nodes)
        assert best is not None, st
        stats += st
    assert max(n.depth for n in nodes) >= 2, "need at least two levels to test refinement"
    deep = [n for n in nodes if n.depth >= 2]
    assert any(n.lb > n.parent.lb for n in deep), "no refinement ever added bounds"
    assert any(len(n.boxes) > 1 for n in nodes), "no node with several boxes"
    for node in nodes:
        check_node(node, prep)
    return stats, len(nodes)


def test_band_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=3, record=nodes, quota="band")
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="band")
    return len(nodes), max(n.depth for n in nodes)


def test_hold_short_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=4, record=nodes,
                             quota="band", hold_short=True)
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="band", hold_short=True)
    return len(nodes), max(n.depth for n in nodes)


def test_free_short_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=4, record=nodes,
                             quota="band", free_short=True)
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="band", free_short=True)
    return len(nodes), max(n.depth for n in nodes)


def test_short_slack_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=4, record=nodes,
                             quota="band", short_slack=True)
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="band", short_slack=True)
    return len(nodes), max(n.depth for n in nodes)


def test_lower_cap_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=4, record=nodes,
                             quota="band", short_slack=True, lower_cap=0.5)
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="band", short_slack=True, lower_cap=0.5)
    return len(nodes), max(n.depth for n in nodes)


def test_upper_invariants():
    prep = small_problem()
    nodes = []
    best, stats = mdl.search(prep, eps1=1.0, max_bins=12, max_depth=4, record=nodes, quota="upper")
    assert best is not None and nodes, stats
    for node in nodes:
        check_node(node, prep, quota="upper")
    return len(nodes), max(n.depth for n in nodes)


def test_pruning_is_exact():
    prep = small_problem(seed=1)
    b1, s1 = mdl.search(prep, eps1=2.0, max_bins=12, max_depth=3, prune=True)
    b2, s2 = mdl.search(prep, eps1=2.0, max_bins=12, max_depth=3, prune=False)
    assert math.isclose(b1.score, b2.score), (b1.score, b2.score)
    return sum(s["pruned"] for s in s1), sum(s["solved"] for s in s1), sum(s["solved"] for s in s2)


if __name__ == "__main__":
    test_gamma()
    stats, n = test_invariants()
    for s in stats:
        print(s)
    print(f"invariants hold on all {n} nodes")
    nb, db = test_band_invariants()
    print(f"band quotas: invariants hold on all {nb} nodes (depth up to {db})")
    nh, dh = test_hold_short_invariants()
    print(f"band + hold_short: invariants hold on all {nh} nodes (depth up to {dh})")
    nf, df_ = test_free_short_invariants()
    print(f"band + free_short: invariants hold on all {nf} nodes (depth up to {df_})")
    ns, ds = test_short_slack_invariants()
    print(f"band + short_slack: invariants hold on all {ns} nodes (depth up to {ds})")
    nl, dl = test_lower_cap_invariants()
    print(f"band + short_slack + lower_cap: invariants hold on all {nl} nodes (depth up to {dl})")
    nu, du = test_upper_invariants()
    print(f"upper-only quotas: invariants hold on all {nu} nodes (depth up to {du})")
    pruned, solved_p, solved_np = test_pruning_is_exact()
    print(f"pruning does not change the best score ({pruned} nodes pruned; "
          f"{solved_p} BIPs solved vs {solved_np} without pruning)")
    print("all tests passed")
