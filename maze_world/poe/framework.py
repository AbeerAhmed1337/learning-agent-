"""poe/framework.py - products of programmatic experts, fitted by maximum likelihood.

Model (per object feature, e.g. "the next cell of patrol j"):

    p(x | scene, action) = (1/Z) * prod_i p_i(x | scene, action) ** w_i ,   Z = sum_x' prod_i p_i(x')^w_i

x ranges over a SUPPORT (a hard constraint: cells outside it get probability 0):
  support="local"    (primary) the object's own cell plus its walkable 4-neighbours, at most 5
                     cells. Valid because every object moves at most one cell per tick (measured:
                     0 exceptions in 1.4M player, patrol and chaser transitions of the training
                     data, see poe/check_local_support.py). The distribution then does not depend
                     on the map size, only on the number of neighbours (2 to 5).
  support="walkable" (secondary) all walkable cells of the level; its confidence falls as the
                     map grows. Kept to measure the difference.
A transition whose true next cell lies outside the support is skipped and counted
(Samples.skipped_outside); it can never be scored.

An expert is a Python function  f(scene, me, action) -> cell | list of cells | None.
  - None            : the expert has no opinion (abstains); its distribution is uniform and
                      therefore has no effect on the product.
  - a cell          : single peak at that cell.
  - a list of cells : equal mass on each listed cell (deviation from the paper, which uses
                      single peaks; needed e.g. for a patrol's random step).
Cells that are walls / outside the map / outside the support are dropped (hard constraint); if
nothing is left the output counts as invalid and the expert abstains for that sample.

Noise: a peaked expert puts a per-cell likelihood ratio R = 1/nu between each listed cell and each
unlisted cell (divided by m for m listed cells). With m cells listed, weight w and no other
expert voting, a listed cell gets  P = (R/m)^w / ( m (R/m)^w + K - m )  where K is the support
size. With the walkable support K grows with the map; with the local support K is 2 to 5.

Policy for long lists: an output of more than MAX_LIST_CELLS cells is invalid (counted, ignored),
and a_i is clamped at 0 so that a long list can never lower the score of the cells it names.

With that choice log p_i(x) = const + a_i * 1[x in S_i] with a_i = log(R / m_i), so the unnormalised
log-score of a cell is the sum over experts of  w_i * a_i  for the experts that list it. Cells that
no expert lists have score 0, which makes Z cheap to compute exactly.

Fitting follows the paper (Sec. 3.2 and appendix A.1): L-BFGS with strong Wolfe line search, an L1
penalty on the weights, then pruning of weights below a threshold. Weights are kept >= 0 by
parameterising w = theta**2. The loss is the SUMMED negative log-likelihood plus l1 * sum(w)
(divided by the sample count inside the optimiser for conditioning; the optimum is the same).

Experts are grouped by the kind of object they predict: "player", "patrol", "chaser". Each kind is
fitted separately. A function in an expert module is an expert if its name starts with
"player_", "patrol_" or "chaser_".
"""

import importlib
import importlib.util
import inspect
import json
import math
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

from poe.objects import KINDS, level_map, make_scene, next_cells

# An expert may list at most this many cells for one prediction. A longer list is not an
# opinion about where the object goes, so it is counted as an invalid output and ignored.
MAX_LIST_CELLS = 25


# ----------------------------------------------------------------------
# Experts
# ----------------------------------------------------------------------
@dataclass
class Expert:
    name: str
    kind: str
    fn: object
    source: str = ""


def collect_experts(module):
    """All functions of `module` named player_* / patrol_* / chaser_*, sorted by name."""
    found = []
    for attr, fn in inspect.getmembers(module, inspect.isfunction):
        if fn.__module__ != module.__name__:
            continue
        for kind in KINDS:
            if attr.startswith(kind + "_"):
                try:
                    source = inspect.getsource(fn)
                except (OSError, TypeError):
                    source = ""
                found.append(Expert(f"{module.__name__}.{attr}", kind, fn, source))
    return sorted(found, key=lambda e: e.name)


def load_experts(spec):
    """`spec` is a dotted module name (poe.trivial_experts) or a path to a .py file."""
    if spec.endswith(".py") or os.path.sep in spec or "/" in spec:
        name = "poe_expert_file_" + os.path.splitext(os.path.basename(spec))[0]
        loaded = importlib.util.spec_from_file_location(name, spec)
        module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(spec)
    return collect_experts(module)


def _to_cells(ret):
    if ret is None:
        return None
    if (isinstance(ret, tuple) and len(ret) == 2
            and all(isinstance(v, (int, np.integer)) for v in ret)):
        return [(int(ret[0]), int(ret[1]))]
    return [(int(c[0]), int(c[1])) for c in ret]


# ----------------------------------------------------------------------
# Data: run the experts over transitions
# ----------------------------------------------------------------------
@dataclass
class Samples:
    kind: str
    expert_names: list
    n: int
    k_cells: np.ndarray          # (n,) size of the support of each sample
    truth: np.ndarray            # (n,) index (into the level's walkable cells) of the true next cell
    level: np.ndarray            # (n,) level index of the sample
    vote_sample: np.ndarray      # (V,) sample id of each vote
    vote_cell: np.ndarray        # (V,) cell index listed by an expert
    vote_expert: np.ndarray      # (V,) expert index
    vote_m: np.ndarray           # (V,) number of cells that expert listed for that sample
    fired: np.ndarray            # (E,) samples where the expert did not abstain
    correct: np.ndarray          # (E,) of those, samples where the true cell was listed
    invalid: np.ndarray          # (E,) outputs dropped by the hard constraint (or empty)
    errors: np.ndarray           # (E,) calls that raised an exception
    support: str = "local"       # "local" or "walkable"
    cell_space: int = 1          # largest number of walkable cells of any level in the samples
    skipped_outside: int = 0     # objects whose true next cell was outside the support


class _Acc:
    def __init__(self, n_experts):
        self.n = 0
        self.skipped = 0
        self.cell_space = 1
        self.k_cells, self.truth, self.level = [], [], []
        self.vs, self.vc, self.ve, self.vm = [], [], [], []
        self.fired = [0] * n_experts
        self.correct = [0] * n_experts
        self.invalid = [0] * n_experts
        self.errors = [0] * n_experts


def load_records(path, max_records=None, seed=0):
    """Load a transitions pickle; optionally a random subset (kept in original order)."""
    import pickle
    with open(path, "rb") as f:
        records = pickle.load(f)
    total = len(records)
    if max_records is not None and max_records < total:
        keep = sorted(random.Random(seed).sample(range(total), max_records))
        records = [records[i] for i in keep]
    meta_path = os.path.splitext(path)[0] + ".meta.json"
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return records, {"file": os.path.basename(path), "records_in_file": total,
                     "records_used": len(records), "subset_seed": seed, "meta": meta}


SUPPORTS = ("local", "walkable")


def compute_samples(records, experts, support="local"):
    """Run every expert on every object of its kind for every record.

    `support` is "local" (own cell + walkable neighbours; primary) or "walkable" (all walkable
    cells; secondary). Returns {kind: Samples} for the kinds that have at least one expert.
    """
    if support not in SUPPORTS:
        raise ValueError(f"support must be one of {SUPPORTS}")
    by_kind = {k: [e for e in experts if e.kind == k] for k in KINDS}
    acc = {k: _Acc(len(by_kind[k])) for k in KINDS if by_kind[k]}
    for rec in records:
        lm = level_map(rec["level"])
        scene = make_scene(rec["obs"], lm)
        truths = next_cells(rec["next_obs"], lm)
        action = rec["action"]
        for kind, a in acc.items():
            a.cell_space = max(a.cell_space, len(lm.cells))
            for j, me in enumerate(scene.instances(kind)):
                true_cell = truths[kind][j]
                cand = {me.pos, *lm.neighbors(me.pos)} if support == "local" else None
                if cand is not None and true_cell not in cand:
                    a.skipped += 1
                    continue
                sid = a.n
                a.n += 1
                a.k_cells.append(len(cand) if cand is not None else len(lm.cells))
                a.truth.append(lm.index[true_cell])
                a.level.append(rec["level"])
                for ei, ex in enumerate(by_kind[kind]):
                    try:
                        ret = _to_cells(ex.fn(scene, me, action))
                    except Exception:
                        a.errors[ei] += 1
                        continue
                    if ret is None:
                        continue
                    cells = sorted({c for c in ret if c in lm.index})
                    if not cells or len(cells) > MAX_LIST_CELLS:
                        a.invalid[ei] += 1
                        continue
                    if cand is not None:
                        cells = [c for c in cells if c in cand]
                        if not cells:
                            a.invalid[ei] += 1
                            continue
                    a.fired[ei] += 1
                    m = len(cells)
                    hit = False
                    for c in cells:
                        ci = lm.index[c]
                        a.vs.append(sid)
                        a.vc.append(ci)
                        a.ve.append(ei)
                        a.vm.append(m)
                        hit = hit or ci == lm.index[true_cell]
                    a.correct[ei] += hit
    out = {}
    for kind, a in acc.items():
        out[kind] = Samples(
            kind=kind, expert_names=[e.name for e in by_kind[kind]], n=a.n,
            k_cells=np.array(a.k_cells, dtype=np.int64), truth=np.array(a.truth, dtype=np.int64),
            level=np.array(a.level, dtype=np.int64),
            vote_sample=np.array(a.vs, dtype=np.int64), vote_cell=np.array(a.vc, dtype=np.int64),
            vote_expert=np.array(a.ve, dtype=np.int64), vote_m=np.array(a.vm, dtype=np.float64),
            fired=np.array(a.fired), correct=np.array(a.correct),
            invalid=np.array(a.invalid), errors=np.array(a.errors),
            support=support, cell_space=a.cell_space, skipped_outside=a.skipped)
    return out


# ----------------------------------------------------------------------
# Likelihood
# ----------------------------------------------------------------------
class _Problem:
    """Vectorised exact log-likelihood of the product of experts over a Samples object."""

    def __init__(self, s, nu):
        self.s = s
        self.n = s.n
        n = s.n
        self.maxk = max(int(s.cell_space), 1)   # size of the cell-index space (not the support)
        key = s.vote_sample * self.maxk + s.vote_cell
        ukeys, inv = np.unique(key, return_inverse=True)
        self.n_keys = len(ukeys)
        self.inv = torch.from_numpy(inv.astype(np.int64))
        self.key_sample = torch.from_numpy((ukeys // self.maxk).astype(np.int64))
        self.vote_e = torch.from_numpy(s.vote_expert)
        # a = log(R / m) is negative when an expert lists m > R = 1/nu cells; such a list would
        # say "these cells are LESS likely than the others", which no expert means. Clamp at 0
        # (no information). With MAX_LIST_CELLS = 25 this only matters for nu > 0.04.
        self.vote_a = torch.from_numpy(np.maximum(np.log((1.0 / nu) / s.vote_m), 0.0)).double()
        truth_key = np.arange(n, dtype=np.int64) * self.maxk + s.truth
        if self.n_keys:
            pos = np.minimum(np.searchsorted(ukeys, truth_key), self.n_keys - 1)
            match = ukeys[pos] == truth_key
        else:
            pos = np.zeros(n, dtype=np.int64)
            match = np.zeros(n, dtype=bool)
        self.pos = torch.from_numpy(pos.astype(np.int64))
        self.match = torch.from_numpy(match)
        n_keys_per_sample = np.bincount((ukeys // self.maxk).astype(np.int64), minlength=n)
        self.unvoted = torch.from_numpy((s.k_cells - n_keys_per_sample).astype(np.float64))
        self.k_cells = torch.from_numpy(s.k_cells.astype(np.float64))

    def parts(self, w):
        """Per-key logits, per-sample log Z, per-sample logit of the true cell."""
        if self.n_keys == 0:
            zeros = torch.zeros(self.n, dtype=torch.float64)
            return torch.zeros(0, dtype=torch.float64), torch.log(self.k_cells), zeros
        logit = torch.zeros(self.n_keys, dtype=torch.float64).scatter_add(
            0, self.inv, w[self.vote_e] * self.vote_a).clamp(max=600.0)
        z = torch.zeros(self.n, dtype=torch.float64).scatter_add(
            0, self.key_sample, torch.exp(logit)) + self.unvoted
        true_logit = torch.where(self.match, logit[self.pos], torch.zeros_like(z))
        return logit, torch.log(z), true_logit

    def nll(self, w):
        _, log_z, true_logit = self.parts(w)
        return (log_z - true_logit).sum()


def fit_weights(samples, l1=1.0, nu=0.01, prune=0.01, epochs=4, max_iter=50, refit=True):
    """Fit one non-negative weight per expert of `samples` by maximum likelihood.

    Returns (weights ndarray, info dict). Experts whose weight ends below `prune` get weight 0.
    """
    n_exp = len(samples.expert_names)
    if samples.n == 0 or n_exp == 0:
        return np.zeros(n_exp), {"note": "no samples or experts"}
    prob = _Problem(samples, nu)
    theta = torch.full((n_exp,), math.sqrt(0.5), dtype=torch.float64, requires_grad=True)
    mask = torch.ones(n_exp, dtype=torch.float64)

    def run():
        opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-10,
                                tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            w = theta ** 2 * mask
            loss = (prob.nll(w) + l1 * w.sum()) / prob.n
            loss.backward()
            return loss

        for _ in range(epochs):
            opt.step(closure)

    run()
    pruned_first = 0
    if prune and refit:
        with torch.no_grad():
            keep = (theta ** 2 * mask) >= prune
            pruned_first = int((mask.bool() & ~keep).sum())
            mask = mask * keep.double()
        if pruned_first:
            run()
    with torch.no_grad():
        w = theta ** 2 * mask
        if prune:
            w = torch.where(w >= prune, w, torch.zeros_like(w))
        nll = float(prob.nll(w))
    return w.numpy(), {"nll_sum": nll, "pruned": int((w == 0).sum()), "l1": l1, "nu": nu,
                       "prune": prune, "epochs": epochs, "max_iter": max_iter}


def evaluate(samples, w, nu=0.01):
    """Likelihood and top-1 accuracy of the fitted product on `samples`.

    top1: the argmax cell is the true cell; ties are shared (credit 1/ties if the true cell is
    among the tied best cells), so "no expert has an opinion" scores about 1/K, not 0 or 1.
    """
    if samples.n == 0:
        return {"n": 0}
    w_t = torch.from_numpy(np.asarray(w, dtype=np.float64))
    prob = _Problem(samples, nu)
    with torch.no_grad():
        logit, log_z, true_logit = prob.parts(w_t)
        nll = (log_z - true_logit)
        tol = 1e-9
        if prob.n_keys:
            key_max = torch.full((prob.n,), float("-inf"), dtype=torch.float64).scatter_reduce(
                0, prob.key_sample, logit, reduce="amax", include_self=True)
        else:
            key_max = torch.full((prob.n,), float("-inf"), dtype=torch.float64)
        best = torch.where(prob.unvoted > 0, key_max.clamp(min=0.0), key_max)
        tied_keys = torch.zeros(prob.n, dtype=torch.float64)
        if prob.n_keys:
            tied_keys = tied_keys.scatter_add(
                0, prob.key_sample, (logit >= best[prob.key_sample] - tol).double())
        tied_unvoted = torch.where(best <= tol, prob.unvoted, torch.zeros_like(best))
        tied = (tied_keys + tied_unvoted).clamp(min=1.0)
        credit = (true_logit >= best - tol).double() / tied
        uniform_nll = torch.log(prob.k_cells)
        per_level = {}
        for lv in np.unique(samples.level):
            sel = torch.from_numpy(samples.level == lv)
            per_level[int(lv)] = {"n": int(sel.sum()), "top1": float(credit[sel].mean()),
                                  "nll": float(nll[sel].mean())}
    return {"n": int(prob.n), "top1": float(credit.mean()), "mean_prob_true": float(torch.exp(-nll).mean()),
            "nll": float(nll.mean()), "uniform_nll": float(uniform_nll.mean()),
            "per_level": per_level}


def expert_report(samples, w):
    """Per-expert coverage (share of samples where it has an opinion) and precision."""
    rows = []
    for i, name in enumerate(samples.expert_names):
        fired = int(samples.fired[i])
        rows.append({
            "expert": name, "weight": float(w[i]),
            "coverage": fired / samples.n if samples.n else 0.0,
            "precision": int(samples.correct[i]) / fired if fired else None,
            "invalid_outputs": int(samples.invalid[i]), "errors": int(samples.errors[i])})
    return rows
