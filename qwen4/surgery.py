"""Changes to the forward pass of one session, and a tap that records what the pass does.

`Surgery` is what a session's decode steps do differently (`Session.surgery`; None: the model as it is, through the
same traced graph as before). Each part is added where the model computes the thing it changes:

    router   [n_layer, 257]      added to a layer's router logits before the top 8 are taken (the last column is the
                                 shared expert's gate logit): -a makes an expert less likely to be chosen, -inf never
    steer    [n_layer, 4, 2048]  added to the four residual streams after a layer, each stream its own vector
    blocks   [n]                 added to the indexer's score of cache block b (4 tokens) in all ten attention layers:
                                 +x pulls a passage into the 512 blocks a token attends, -inf makes it unretrievable.
                                 Blocks past n are left alone. Only past 2,051 tokens of context: before that every
                                 block is attended and there are no scores
    ple_gain, ngram_gain         the n-gram block's rows scaled: all of them, and the rows of given (t1, t2) bigrams
                                 and (t1, t2, t3) trigrams ending at the token

Only decode steps: a prompt is read by the model as it is (so a kept session serves any surgery), and the MTP
block drafts as ever. Its drafts are checked by the changed model, so the tokens are the changed model's; fewer
drafts are kept the further it is from the original.

What the parts do not reach: a masked block cannot be attended, but what the linear-attention layers took from
it while it was read is in their state. Reading a passage with its own state is the caller's business (fork the
session before the passage, read on without it).

`Tap` records, over a prompt pass (`Qwen4.tap`), how often each expert is among the eight, the router's mean
probabilities, and the mean of each residual stream after each layer: the readings `contrast` turns into a
`Surgery` that moves one body of text towards another.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()


@dataclass(eq=False)
class Surgery:
    router: np.ndarray | None = None
    steer: np.ndarray | None = None
    blocks: np.ndarray | None = None
    ple_gain: float = 1.0
    ngram_gain: dict = field(default_factory=dict)  # {(t1, t2) or (t1, t2, t3): gain}
    apply_prefill: bool = False  # offline/eval only: also apply router bias during prefill (`from_expert_mask`)
    _mx: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_expert_mask(cls, keep_mask: np.ndarray, *, min_keep: int = 8, apply_prefill: bool = True) -> "Surgery":
        """Build a router-mask Surgery from a boolean keep mask `[n_layer, n_expert]`.

        Pruned experts receive `-inf` router logits (exact match to structural expert removal); the shared expert
        column (`n_expert`) stays `0.0`.
        """
        mask = np.asarray(keep_mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError(f"keep_mask must be 2D [n_layer, n_expert], got shape {mask.shape}")
        kept_per_layer = mask.sum(axis=-1)
        if int(kept_per_layer.min()) < min_keep:
            raise ValueError(f"keep_mask retains only {int(kept_per_layer.min())} experts on a layer (< min_keep={min_keep})")
        L, E = mask.shape
        router = np.zeros((L, E + 1), dtype=np.float32)
        router[:, :E] = np.where(mask, 0.0, -np.inf)
        return cls(router=router, apply_prefill=apply_prefill)

    def router_mx(self, cfg) -> mx.array:
        if "router" not in self._mx:
            r = np.zeros((cfg.n_layer, cfg.n_expert + 1), dtype=np.float32) if self.router is None else np.asarray(self.router, dtype=np.float32)
            assert r.shape == (cfg.n_layer, cfg.n_expert + 1), r.shape
            self._mx["router"] = mx.array(r)
        return self._mx["router"]

    def steer_mx(self, cfg) -> mx.array:
        if "steer" not in self._mx:
            s = np.zeros((cfg.n_layer, cfg.hc, cfg.d), dtype=np.float32) if self.steer is None else np.asarray(self.steer, dtype=np.float32)
            assert s.shape == (cfg.n_layer, cfg.hc, cfg.d), s.shape
            self._mx["steer"] = mx.array(s)
        return self._mx["steer"]

    def blocks_mx(self, n_cap: int) -> mx.array:
        """The block biases for buffers with room for n_cap blocks."""
        if self._mx.get("blocks_n") != n_cap:
            b = np.zeros(n_cap, dtype=np.float32)
            if self.blocks is not None:
                n = min(n_cap, len(self.blocks))
                b[:n] = np.asarray(self.blocks[:n], dtype=np.float32)
            self._mx["blocks"], self._mx["blocks_n"] = mx.array(b), n_cap
        return self._mx["blocks"]

    def changed(self) -> None:
        """After assigning to a part in place: the arrays the steps read are built again."""
        self._mx.clear()

    def ple(self, e: mx.array, tokens: list[int], n_new: int, heads: int, dim: int) -> mx.array:
        """The n-gram rows e [n_new, 2 * heads * dim] of the last n_new of `tokens`, scaled (bigram rows first)."""
        if self.ple_gain == 1.0 and not self.ngram_gain:
            return e
        g = np.full((n_new, 2 * heads), self.ple_gain, dtype=np.float32)
        if self.ngram_gain:
            for i in range(n_new):
                p = len(tokens) - n_new + i
                for n in (2, 3):
                    if p - n + 1 >= 0:
                        gain = self.ngram_gain.get(tuple(tokens[p - n + 1 : p + 1]))
                        if gain is not None:
                            g[i, (n - 2) * heads : (n - 1) * heads] *= gain
        return e * mx.array(np.repeat(g, dim, axis=1))


def rows_of(surgeries: list, nts: tuple, cfg, caps: list[int]):
    """The step's extra inputs for sessions feeding nts[b] tokens each: router biases [n_layer, N, 257], stream
    vectors [n_layer, N, hc, d] (a session without surgery: zeros) and each session's block biases [caps[b]]."""
    zero = Surgery()
    sur = [s if s is not None else zero for s in surgeries]
    rb = [mx.broadcast_to(s.router_mx(cfg)[:, None], (cfg.n_layer, n, cfg.n_expert + 1)) for s, n in zip(sur, nts)]
    sv = [mx.broadcast_to(s.steer_mx(cfg)[:, None], (cfg.n_layer, n, cfg.hc, cfg.d)) for s, n in zip(sur, nts)]
    one = len(sur) == 1
    return (rb[0] if one else mx.concatenate(rb, axis=1)), (sv[0] if one else mx.concatenate(sv, axis=1)), [s.blocks_mx(n) for s, n in zip(sur, caps)]


class Tap:
    """Sums over the tokens of prompt passes: set as `model.tap`, read with `stats`.

    With `reap=True`, also accumulates per-layer per-expert REAP saliency (`g_{l,e}(x) * ||E_{l,e}(x)||_2`)
    and unweighted expert activation norms (`||E_{l,e}(x)||_2`) in float64 for structural expert pruning.
    """

    def __init__(self, cfg, skip: int = 0, reap: bool = False):
        self.cfg, self.skip, self.reap = cfg, skip, reap
        L, E = cfg.n_layer, cfg.n_expert
        self.n = 0
        self.picked = mx.zeros((L, E))
        self.prob = mx.zeros((L, E))
        self.resid = mx.zeros((L, cfg.hc, cfg.d))
        self._p, self._k, self._r = [], [], []
        if reap:
            self.reap_sum = np.zeros((L, E), dtype=np.float64)
            self.norm_sum = np.zeros((L, E), dtype=np.float64)
            self.prob_sum = np.zeros((L, E), dtype=np.float64)
            self.count = np.zeros((L, E), dtype=np.int64)
            self._reap, self._norm = [], []

    def router(self, i: int, probs: mx.array, idx: mx.array) -> None:
        probs, idx = probs[self.skip :], idx[self.skip :]
        self._p.append(probs.sum(0))
        self._k.append(mx.zeros(self.cfg.n_expert).at[idx.reshape(-1)].add(1.0))

    def expert_norms(self, i: int, norms: mx.array, w: mx.array, idx: mx.array) -> None:
        """Accumulate per-selected-expert L2 norms `[T, k]` and router-weighted REAP saliency for layer `i`."""
        norms, w, idx = norms[self.skip :], w[self.skip :], idx[self.skip :]
        flat_idx = idx.reshape(-1)
        flat_n = norms.astype(mx.float32).reshape(-1)
        flat_wn = (w.astype(mx.float32) * norms.astype(mx.float32)).reshape(-1)
        E = self.cfg.n_expert
        self._reap.append(mx.zeros(E, dtype=mx.float32).at[flat_idx].add(flat_wn))
        self._norm.append(mx.zeros(E, dtype=mx.float32).at[flat_idx].add(flat_n))

    def residual(self, i: int, R: mx.array) -> None:
        self._r.append(R[self.skip :].astype(mx.float32).sum(0))

    def end(self, T: int) -> None:
        """After a pass of T tokens: fold its sums in (evaluated, so the pass's activations are let go)."""
        if T <= self.skip:
            self._p, self._k, self._r = [], [], []
            if self.reap:
                self._reap, self._norm = [], []
            return
        p_pass, k_pass, r_pass = mx.stack(self._p), mx.stack(self._k), mx.stack(self._r)
        self.prob, self.picked, self.resid = self.prob + p_pass, self.picked + k_pass, self.resid + r_pass
        self.n += T - self.skip
        self._p, self._k, self._r = [], [], []
        if self.reap:
            reap_pass, norm_pass = mx.stack(self._reap), mx.stack(self._norm)
            self._reap, self._norm = [], []
            mx.eval(self.prob, self.picked, self.resid, p_pass, k_pass, reap_pass, norm_pass)
            self.prob_sum += np.asarray(p_pass, dtype=np.float64)
            self.count += np.rint(np.asarray(k_pass, dtype=np.float64)).astype(np.int64)
            self.reap_sum += np.asarray(reap_pass, dtype=np.float64)
            self.norm_sum += np.asarray(norm_pass, dtype=np.float64)
        else:
            mx.eval(self.prob, self.picked, self.resid)

    def stats(self) -> dict:
        n = max(self.n, 1)
        out = {"n": self.n, "picked": np.array(self.picked) / n, "prob": np.array(self.prob) / n, "resid": np.array(self.resid) / n}
        if self.reap:
            denom = np.maximum(self.count, 1)
            out.update(
                {
                    "count": self.count.copy(),
                    "reap_sum": self.reap_sum.copy(),
                    "norm_sum": self.norm_sum.copy(),
                    "prob_sum": self.prob_sum.copy(),
                    "reap_mean": (self.reap_sum / denom).astype(np.float32),
                    "ean_mean": (self.norm_sum / denom).astype(np.float32),
                }
            )
        return out


def contrast(a: dict, b: dict, min_rate: float = 0.002) -> dict:
    """What tells text A from text B (two `Tap.stats`), as the parts of a Surgery that moves A towards B.

    experts  [n_layer, E] log of how much more often an expert is among the eight on A than on B (0 where it is
             rare on both: under `min_rate` of tokens)
    steer    [n_layer, hc, d] mean residual of B minus that of A, per layer and stream
    """
    eps = 1e-4
    ratio = np.log((a["picked"] + eps) / (b["picked"] + eps))
    ratio[(a["picked"] < min_rate) & (b["picked"] < min_rate)] = 0.0
    return {"experts": ratio.astype(np.float32), "steer": (b["resid"] - a["resid"]).astype(np.float32),
            "norm": np.linalg.norm((a["resid"] + b["resid"]) / 2, axis=-1).astype(np.float32)}


def router_bias(experts: np.ndarray, top: float = 0.03, alpha: float = 4.0, boost: float = 0.0) -> np.ndarray:
    """A router bias from `contrast`'s expert ratios: -alpha on the `top` share of (layer, expert) slots most typical
    of A, +boost on the share most typical of B."""
    L, E = experts.shape
    out = np.zeros((L, E + 1), dtype=np.float32)
    k = max(1, int(round(top * L * E)))
    flat = experts.reshape(-1)
    order = np.argsort(flat)
    down = order[-k:][flat[order[-k:]] > 0]
    up = order[:k][flat[order[:k]] < 0]
    out[down // E, down % E] = -alpha
    if boost:
        out[up // E, up % E] = boost
    return out
