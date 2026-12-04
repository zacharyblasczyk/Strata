"""Offline replay of a --dump-routing trace through the expert cache policies.

    python replay_cache_policy.py TRACE.bin PROFILE.bin SLOTS [--every 4 --decay 0.7 --swaps 96 --margin 1.5 --mincand 2.0]

Trace record = int32 layer, int32 k, k int32 ids, k float32 weights; the verify window writes one record per token and
layer, so a layer group is the run of records with one layer and a window starts when the layer does not rise.
The simulated adaptive tier is generate.cpp's adapt(): usage += 1 per routed entry, a round every `every` windows, per
layer the best non-resident (usage >= mincand) against the worst resident (needs margin), the best `swaps` over all
layers, usage *= decay.  Reports the share of routed entries served by the cache (the engine's "hits / all routed").
"""
import sys
import numpy as np

NL, NE = 48, 512


def load_trace(path, n_layers=NL):
    raw = np.fromfile(path, dtype=np.int32)
    if len(raw) < 2:
        return [], 0
    k = int(raw[1])
    if k <= 0:
        return [], 0
    rec = 2 + 2 * k
    if len(raw) < rec:
        return [], k
    raw = raw[: (len(raw) // rec) * rec].reshape(-1, rec)
    layer = raw[:, 0]
    ids = raw[:, 2:2 + k]
    # layer groups
    chg = np.flatnonzero(np.diff(layer) != 0) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(layer)]])
    windows, cur, last = [], None, -1
    for s, e in zip(starts, ends):
        l = int(layer[s])
        if cur is None or l <= last:
            if cur is not None:
                windows.append(cur)
            cur = []
        cur.append((l, ids[s:e]))
        last = l
    if cur:
        windows.append(cur)
    # keep complete windows only
    return [w for w in windows if len(w) == n_layers], k


def load_profile(path, slots, n_layers=None, n_expert=None):
    with open(path, "rb") as f:
        if f.read(4) != b"STRP":
            raise ValueError(f"{path}: not a Strata profile")
        hdr = np.frombuffer(f.read(20), dtype=np.uint32)
        pnl, pne, n_ranked = int(hdr[1]), int(hdr[2]), int(hdr[4])
        if n_layers is not None and pnl != n_layers:
            raise ValueError(f"{path}: profile has {pnl} layers, expected {n_layers}")
        if n_expert is not None and pne != n_expert:
            raise ValueError(f"{path}: profile has {pne} experts, expected {n_expert}")
        pairs = np.frombuffer(f.read(4 * n_ranked), dtype=np.uint16).reshape(-1, 2)
    return pairs[:max(0, slots)]


class Policy:
    def __init__(self, every=4, decay=0.7, swaps=96, margin=1.5, mincand=2.0, mode='entries', mingain=0.0, posw=1.0):
        self.every, self.decay, self.swaps, self.margin, self.mincand = every, decay, swaps, margin, mincand
        self.mode, self.mingain, self.posw = mode, mingain, posw


def adapt_round(res, usage, pol, n_layers=None):
    nl = res.shape[0] if n_layers is None else n_layers
    sw = []
    for l in range(nl):
        u = usage[l]
        r = res[l]
        cand = np.flatnonzero(~r & (u >= pol.mincand))
        vict = np.flatnonzero(r)
        if len(cand) == 0 or len(vict) == 0:
            continue
        cand = cand[np.argsort(-u[cand], kind="stable")]
        vict = vict[np.argsort(u[vict], kind="stable")]
        n = min(len(cand), len(vict))
        gain = u[cand[:n]] - u[vict[:n]]
        ok = u[cand[:n]] >= u[vict[:n]] + pol.margin
        # the engine stops at the first pair that does not clear the margin
        bad = np.flatnonzero(~ok)
        n2 = int(bad[0]) if len(bad) else n
        for i in range(n2):
            sw.append((gain[i], l, int(cand[i]), int(vict[i])))
    sw.sort(key=lambda t: -t[0])
    sw = [t for t in sw if t[0] >= pol.mingain][: pol.swaps]
    for g, l, i, o in sw:
        res[l, i] = True
        res[l, o] = False
    return len(sw)


def simulate(windows, init, pol, reset_every=0, n_layers=NL, n_expert=NE):
    res = np.zeros((n_layers, n_expert), bool)
    if len(init) > 0:
        res[init[:, 0], init[:, 1]] = True
    usage = np.zeros((n_layers, n_expert))
    hits = ent = swaps = 0
    miss_ent = miss_dist = 0
    for wi, w in enumerate(windows):
        for l, ids in w:
            r = res[l, ids]
            hits += int(r.sum())
            ent += r.size
            ms = ids[~r]
            miss_ent += len(ms)
            miss_dist += len(np.unique(ms))
            if pol.mode == 'distinct':
                usage[l, np.unique(ids)] += 1.0
            elif pol.posw != 1.0:
                wts = np.repeat(pol.posw ** np.arange(ids.shape[0]), ids.shape[1])
                np.add.at(usage[l], ids.ravel(), wts)
            else:
                np.add.at(usage[l], ids.ravel(), 1.0)
        if (wi + 1) % pol.every == 0:
            swaps += adapt_round(res, usage, pol, n_layers=n_layers)
            usage *= pol.decay
    return dict(share=hits / max(1, ent), swaps=swaps, windows=len(windows), entries=ent, miss_ent=miss_ent,
                miss_dist=miss_dist)


def static_oracle(windows, slots, n_layers=NL, n_expert=NE):
    cnt = np.zeros((n_layers, n_expert))
    for w in windows:
        for l, ids in w:
            np.add.at(cnt[l], ids.ravel(), 1.0)
    tot = cnt.sum()
    if tot <= 0:
        return 0.0
    flat = np.argsort(-cnt.ravel(), kind="stable")[:slots]
    return float(cnt.ravel()[flat].sum() / tot)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace")
    ap.add_argument("profile")
    ap.add_argument("slots", type=int)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--decay", type=float, default=0.7)
    ap.add_argument("--swaps", type=int, default=96)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--mincand", type=float, default=2.0)
    ap.add_argument("--n-layer", type=int, default=NL)
    ap.add_argument("--n-expert", type=int, default=NE)
    a = ap.parse_args()
    if a.n_layer <= 0 or a.n_expert <= 0 or a.slots < 0:
        ap.error("--n-layer and --n-expert must be positive, slots non-negative")

    nl, ne, slots = a.n_layer, a.n_expert, a.slots
    pol = Policy(every=a.every, decay=a.decay, swaps=a.swaps, margin=a.margin, mincand=a.mincand)
    windows, k = load_trace(a.trace, n_layers=nl)
    if not windows:
        raise SystemExit(f"no complete {nl}-layer windows in {a.trace}")
    print("windows", len(windows), "k", k, "tokens/window", np.mean([len(w[0][1]) for w in windows]))
    try:
        init = load_profile(a.profile, slots, n_layers=nl, n_expert=ne)
    except ValueError as e:
        raise SystemExit(str(e))
    print("static oracle (top-%d by this trace's own counts): %.4f" % (slots, static_oracle(windows, slots, n_layers=nl, n_expert=ne)))
    base = simulate(windows, init, Policy(every=10**9), n_layers=nl, n_expert=ne)
    print("profile only, no adaptation: %.4f" % base["share"])
    cur = simulate(windows, init, pol, n_layers=nl, n_expert=ne)
    print("policy every %d, swaps %d, decay %.2f: share %.4f, swaps %d (%.2f/window); miss entries %d, distinct misses %d "
          "(%.1f%% fewer reads)" % (pol.every, pol.swaps, pol.decay, cur["share"], cur["swaps"], cur["swaps"] / max(1, cur["windows"]),
                                    cur["miss_ent"], cur["miss_dist"],
                                    100 * (1 - cur["miss_dist"] / max(1, cur["miss_ent"]))))
