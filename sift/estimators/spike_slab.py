"""A Bayesian search for the columns, curves and pairs that a target depends on: the engine of ``select_bayes``.

1. Short fits of lines and differences settle the noise: averages shared by an entity or a time stamp, noise that
   lingers from row to row, outlying values of the target, or, for a yes/no target, the response and row weights of a
   logistic working fit. Use one-dimensional Bernoulli likelihoods to correct its larger score statistics.
2. Look at what the model so far leaves over and shortlist curves and pairs.
3. Give effects that are very strong for the number of rows finer shapes, and take out what boosted trees of these
   columns still explain. Otherwise look-alike columns would be taken in to mend what a shape misses.
4. Sample models built from straight lines, scaled differences of correlated columns, curves and pairs. The sampler
   integrates the sizes of the effects out and averages over models, so the evidence decides which kinds are used.
5. ``rank`` orders the columns by the credit each is expected to earn; ``selected`` are those with a role in more than
   half of the sampled models.

The amount of work is fixed, without a clock: the same data and seed give the same answer on the same kind of machine.
Another kind of processor rounds differently, and long random searches then drift apart as far as with another seed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits

from sift._numba import njit_optional_cache

F = np.float32
# The search: shapes per column, columns with curves, pairs by product alone, pairs by product and own shapes, functions
# multiplied in a pair, columns in the scan over all pairs.
SHAPES, CURVES, PRODUCTS, SURFACES, FUNCS, SCANNED = 9, 60, 50, 25, 3, 2500
FINE = 6  # further shapes, for the columns that need them
STRONG = 1000.0  # squared t-value from which a missing hundredth of an effect would look like an effect of its own
LOOKS = 2  # looks at what is left
MOST_TERMS, STEPS, SWEEPS, CHAINS = 100, 30, 150, 8  # most terms at once, draws in a round, rounds, independent repeats
FIRST_CLIP = 4.0  # robust standard deviations of the raw target
DUPLICATE = 0.9  # correlation from which columns stand in for each other in the ranking
# Terms of a curve: raw value, then rank polynomials of growing degree. Size and starting chance of use shrink with
# roughness. The further shapes come last.
CURVE_SIZE = np.array([1, 1, 1, 0.7, 0.5, 0.35, 0.25, 0.2, 0.15] + [0.3] * FINE)
CURVE_ON = np.array([0.5, 0.5, 0.5, 0.35, 0.25, 0.2, 0.15, 0.12, 0.1] + [0.15] * FINE)
# Terms of a pair: two own shapes of each column, then products of (rank, rank squared, raw value) of both.
PAIR_SIZE = np.array([1, 1, 1, 1, 1, 0.6, 0.3, 0.6, 0.4, 0.2, 0.3, 0.2, 0.1])
PAIR_ON = np.array([0.4, 0.4, 0.4, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3, 0.2, 0.3, 0.2, 0.2])
FADE = (2.0, 4.0, 8.0)  # how fast outlying noise may lose its say
COVER = 5  # rows of the rarer class that a shape must rest on, for yes/no targets
TILTS = 128  # knots on each side of the score profile
TRUST = 6.0  # how many effects the starting chances are worth before the data takes over
GRID = np.array(
    [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024, 2.048]
)  # possible squared effect sizes, in noise variances
NEAR, SHARE = 0.88, 0.35  # columns this correlated share a vote, and how fully
BLOCK = 1024  # rows in a block of a long sum
BLUR = 1e-4  # share of noise every column is taken to have
LEFT = 0.01  # least share of the target that is taken to be noise: no shape is exact
PAIR_R, POWER, MOST = 0.6, 12.0, 150_000  # differences: least correlation, preference for closer columns, longest list


def _prep(X, w):
    """Filled columns as clipped z-scores; then the columns that reach further, and what the clipping took from them."""
    raw = np.array(X, dtype=F)
    ok = np.isfinite(raw)
    if not ok.all():
        raw[~ok] = 0
        m = raw.sum(axis=0, dtype=np.float64) / np.maximum(ok.sum(axis=0), 1)
        raw = np.where(ok, raw, m.astype(F))
    np.clip(raw, -1e15, 1e15, out=raw)
    Z = _scaled(raw, w)
    wild = np.flatnonzero(np.abs(Z).max(axis=0) > 20)
    if len(wild):  # one absurd value would set the scale of its whole column
        R = raw[:, wild]
        low, mid, high = np.percentile(R, (25, 50, 75), axis=0).astype(F)
        reach = np.where(high > low, 100 * (high - low), np.inf).astype(F)
        R = _scaled(np.clip(R, mid - reach, mid + reach), w)
        Z[:, wild] = _scaled(np.clip(R, -8, 8), w)
    far = np.union1d(np.flatnonzero(np.abs(Z).max(axis=0) > 8), wild).astype(np.int64)
    tail = Z[:, far] - np.clip(Z[:, far], -8, 8)
    if len(wild):
        tail[:, np.searchsorted(far, wild)] = R - np.clip(R, -8, 8)
    return np.clip(Z, -8, 8, out=Z), far, tail


def _scaled(A, w):
    m = w @ A
    Z = A - m
    sd = np.sqrt(w @ (Z * Z))
    return np.where(sd > 1e-9 + 1e-6 * np.abs(m), Z / np.maximum(sd, 1e-30), 0).astype(F)


@njit_optional_cache("f4[:,::1](f4[:,:])")
def _ranks(Z):
    """Share of rows below each value, scaled to -1..1, one row per column of Z. Values are counted in bins, and crowded
    bins are split once more; equal values share a rank. Columns that crowd even the small bins with different values
    are sorted."""
    n, p = Z.shape
    x = np.empty((p, n), np.float32)
    z, bins, finer, part = (
        np.empty(n, np.float32),
        np.empty(n, np.int64),
        np.empty(n, np.int64),
        np.empty(1026, np.int64),
    )
    for j in range(p):
        z[:] = Z[:, j]
        count = np.zeros(1026)
        for i in range(n):
            bins[i] = int((z[i] + 8.0) * 64)
            count[bins[i]] += 1
        crowded = 0
        for b in range(1026):
            part[b] = -1
            if count[b] > 0.02 * n:
                part[b] = crowded
                crowded += 1
        fine, first, mixed = (
            np.zeros((crowded, 256)),
            np.zeros((crowded, 256), np.float32),
            np.zeros((crowded, 256), np.bool_),
        )
        for i in range(n if crowded else 0):
            k = part[bins[i]]
            if k >= 0:
                t = finer[i] = int(((z[i] + 8.0) * 64 - bins[i]) * 256)
                if fine[k, t] == 0:
                    first[k, t] = z[i]
                elif z[i] != first[k, t]:
                    mixed[k, t] = True
                fine[k, t] += 1
        below, sort = 0.0, False
        for b in range(1026):
            count[b], below = below, below + count[b]
            if part[b] >= 0:
                inside = count[b]
                for t in range(256):
                    c = fine[part[b], t]
                    sort = sort or (mixed[part[b], t] and c > 0.02 * n)
                    fine[part[b], t], inside = inside + 0.5 * c, inside + c
        if not sort:
            for i in range(n):
                b = bins[i]
                if part[b] >= 0:
                    x[j, i] = 2 * fine[part[b], finer[i]] / n - 1
                else:
                    x[j, i] = 2 * (count[b] + ((z[i] + 8.0) * 64 - b) * (count[b + 1] - count[b])) / n - 1
        else:
            o = np.argsort(z)
            a = 0
            while a < n:
                b = a + 1
                while b < n and z[o[b]] == z[o[a]]:
                    b += 1
                for t in range(a, b):
                    x[j, o[t]] = (a + b) / n - 1.0
                a = b
    return x


@njit_optional_cache("f8[:,::1](f4[:,::1],f4[::1],f4[::1],i8)", fastmath=True)
def _bends(x, v, w, K):
    """Squared correlation of v with rank polynomials 2..K of every column, each on its own."""
    p, n = x.shape
    out = np.empty((K - 1, p))
    P = np.empty((K + 1, n), np.float32)
    P[0] = 1
    for j in range(p):
        P[1] = x[j]
        for k in range(1, K):
            a, b = np.float32((2 * k + 1) / (k + 1)), np.float32(k / (k + 1))
            m = q = c = np.float32(0)
            for i in range(n):
                f = a * x[j, i] * P[k, i] - b * P[k - 1, i]
                P[k + 1, i] = f
                m += w[i] * f
                q += w[i] * f * f
                c += v[i] * f
            out[k - 1, j] = c * c / max(q - m * m, 1e-3)
    return out


def _cross(A, B):
    """A.T @ B, added up in blocks of rows: one long sum in single precision would lose too many digits."""
    total = 0
    for i in range(0, len(A), BLOCK):
        a, b = A[i : i + BLOCK], B[i : i + BLOCK]
        total = total + (a.T @ (a if B is A else b)).astype(np.float64)
    return total.astype(F)


class Noise:
    """Row weights and the noise that rows share. Calling it filters the target and every function alike: first the part
    of the noise that lingers from one row of an entity to the next, then, for each label (entity, time), the share of
    every level's average that is put down to shocks, then the overall level."""

    def __init__(self, w, codes=(), shares=(), linger=0.0, follows=None, least=0.0):
        self.codes = codes
        self.w, self.maps, self.least = w, [], least  # least: fewest rows (by weight) a shape may rest on
        self.linger, self.follows = linger, follows  # follows: rows whose previous row belongs to the same entity
        self.lost = float(sum(s.sum() for s in shares))
        self.volume = sum(np.log(1 - np.minimum(s, 1 - 1e-6)).sum() for s in shares)  # log determinant of the filter
        if linger:
            self.volume += 0.5 * (len(w) - follows.sum()) * np.log(1 - linger**2)
        for u, s in zip(codes, shares):
            one = self.shock(u)
            S = sp.csr_matrix((one, (u, np.arange(len(w)))), shape=(len(s), len(w)))
            self.maps.append((S.multiply(w).tocsr().astype(F), S.T.tocsr(), np.maximum(S @ (w * one), 1e-12), s))
        self.level = None  # what the filter makes of a constant: it tells how many rows an entity has
        if self.maps or linger:
            one = self.filtered(np.ones(len(w)))
            if w @ (one * one) > 1e-6:
                self.level = (one / np.sqrt(w @ (one * one))).astype(F)

    def lingering(self, f):
        if not self.linger:
            return f
        k = np.where(self.follows, self.linger, 0).astype(F)
        c = np.where(self.follows, 1, np.sqrt(1 - self.linger**2)).astype(F)
        if f.ndim == 2:
            k, c = k[:, None], c[:, None]
        g = f * c
        g[1:] -= k[1:] * f[:-1]
        return g

    def shock(self, u):
        """What a shock to all rows of a level looks like after the filter for lingering noise, up to its size. The first
        row of an entity keeps more of it than the later ones, so a plain average would not take it out."""
        one = np.ones(len(u), F)
        if self.linger and _stays(u, self.follows):
            one = self.lingering(one)
            one /= np.sqrt(self.w @ (one * one))
        return one

    def filtered(self, f):
        f = self.lingering(f)
        for Sw, St, tot, s in self.maps:
            k = (s / tot).astype(F)
            f = f - St @ ((Sw @ f) * (k if f.ndim == 1 else k[:, None])).astype(F)
        return f

    def __call__(self, f):
        if self.maps or self.linger:
            f = self.filtered(f - self.w @ f)
        return self.centred(f)

    def back(self, v):
        """Transpose of the filter: v times any filtered function is back(v) times the function itself."""
        v = v - self.w * (v.sum() if self.level is None else self.level * (self.level @ v))
        for Sw, St, tot, s in reversed(self.maps):
            v = v - Sw.T @ ((St.T @ v) * (s / tot).astype(F))
        if self.linger:
            k = np.where(self.follows, self.linger, 0)
            g = v * np.where(self.follows, 1, np.sqrt(1 - self.linger**2))
            g[:-1] -= k[1:] * v[1:]
            v = g
        return v.astype(F)

    def centred(self, f):
        """A filtered function without the overall level."""
        if self.level is None:
            return f - self.w @ f
        m = (self.w * self.level) @ f
        return f - (self.level * m if f.ndim == 1 else self.level[:, None] * m)

    def undo(self, f):
        """The function (up to a constant) that the filter turns into f."""
        for Sw, St, tot, s in reversed(self.maps):
            s = np.minimum(s, 0.98)
            f = f + St @ ((Sw @ f) / tot * s / (1 - s))
        if self.linger:
            f = _carry(np.asarray(f, dtype=np.float64), self.follows, self.linger)
        return f - self.w @ f


def _stays(u, follows):
    """Whether every entity keeps one level of the label over all its rows."""
    return bool((u[1:] == u[:-1])[follows[1:]].all())


@njit_optional_cache("f8[::1](f8[::1], b1[::1], f8)")
def _carry(f, follows, k):
    g = f.copy()
    for i in range(len(f)):
        g[i] = f[i] + k * g[i - 1] if follows[i] else f[i] / np.sqrt(1 - k * k)
    return g


def _hidden(w, spread, follows):
    """How much of the likeness of neighbouring rows is hidden when the average of their entity is taken out: noise that
    does not linger then looks as if it turned around, the more so the shorter the entity."""
    u, w = np.cumsum(~follows) - 1, w.astype(np.float64)
    tot = np.bincount(u, w)
    a, q = w * spread / tot[u], (np.bincount(u, w * w * spread) / tot**2)[u]
    var, i = (spread - 2 * a + q) / spread, np.flatnonzero(follows)
    both = (a[i] + a[i - 1] - q[i]) / np.sqrt(spread[i] * spread[i - 1])
    b = float(both.sum() / np.sqrt(max(var[i].sum() * var[i - 1].sum(), 1e-12)))
    return b / (1 + b)


def _judge(r, codes, follows, w, spread):
    """The noise model that fits residuals r: how much lingers from row to row within an entity, and how much of each
    level's average is shared (random-effects estimate). spread: the noise variance of every row, 1 on average."""
    n = len(r)
    full = Noise(w, codes, [np.ones(u.max() + 1) for u in codes])
    lost = sum(u.max() for u in codes)
    linger = 0.0
    e = full(r)
    row, whole = float(w @ (e * e)), float(w @ (r - w @ r) ** 2)
    if follows is not None and row > 1e-9 * whole:
        e, i = e / np.sqrt(spread), np.flatnonzero(follows)
        k = float(e[i] @ e[i - 1] / max(np.sqrt((e[i] @ e[i]) * (e[i - 1] @ e[i - 1])), 1e-12))
        k += (1 + 3 * k) * _hidden(w, spread, follows)
        if k > max(0.05, 4 / np.sqrt(len(i))):
            linger = min(k, 0.97)
    if linger:  # a time shock also shows differently in the first row of an entity: a level of its own
        codes = [u if _stays(u, follows) else np.unique(2 * u + follows, return_inverse=True)[1] for u in codes]
        lost = sum(u.max() for u in codes)
        full = Noise(w, codes, [np.ones(u.max() + 1) for u in codes], linger, follows)
    ve = max(float(n * (w @ full(r) ** 2) / max(n - lost, 1)), 1e-6 * whole, 1e-30)
    if linger:
        r = full.lingering(r - w @ r)
    shares = []
    for u in codes:
        one = full.shock(u)
        v = w * one
        tot = np.bincount(u, v * one)
        cnt = tot**2 / np.maximum(
            np.bincount(u, np.square(v, dtype=np.float64) * spread), 1e-30
        )  # rows a level is worth: uneven weights make averages noisier
        mean = np.bincount(u, v * r) / np.maximum(tot, 1e-12) - v @ r
        va = max(0.0, tot @ mean**2 - ve * (tot / cnt).sum())
        shares.append(1 - np.sqrt(ve / (ve + cnt * va)))
    return Noise(w, codes, shares, linger, follows)


def _orth(funcs, w, tol=0.08, center=None, plain=1, done=()):
    """Orthonormal functions of each column (weighted), in the given order. The plain ones may rest on few rows. Fine
    functions come on top of those already done: a small part that is new is enough, if it rests on 30 rows."""
    out, least = list(done), center.least if center else 0
    for f in funcs:
        f = center(f) if center else f - w @ f
        n0 = np.sqrt(w @ (f * f)) + 1e-9
        if center and (center.maps or center.linger) and not out:
            n0 = np.maximum(n0, 0.25)  # hardly anything left once shared averages are gone
        for q in [*out, *out] if done else out:  # twice, as rounding matters for small parts
            f = f - q * (w @ (f * q))
        s = np.sqrt(w @ (f * f))
        f = np.where(s > tol * n0, f / np.maximum(s, 1e-9), 0).astype(F)
        rows = max(least, 30) if done else least if len(out) >= plain else 0
        if rows:
            f = np.where((w @ f**4) * (w @ w) * rows > 1, 0, f).astype(F)
        out.append(f)
    return out[len(done) :]


def _legendre(x, K):
    P = [np.ones_like(x), x]
    for k in range(1, K):
        P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
    return P[1:]


def _lbf_terms(z2, s):
    return 0.5 * z2 * s / (1 + s) - 0.5 * np.log1p(s)


def _nested(t):
    """Average Bayes factor over models using the first 1..K functions."""
    c = np.cumsum(t, axis=0)
    m = c.max(axis=0)
    return m + np.log(np.exp(c - m).mean(axis=0))


class PairScan:
    """Products of rank functions over all pairs. Everything that does not depend on the target is computed once."""

    def __init__(self, L, sw, keep, C):
        self.keep, self.sw = keep, sw
        self.A = L  # functions of the kept columns only
        few = slice(None, None, max(1, len(sw) // 1500))  # variances of products need only some of the rows
        A = [a[few] for a in self.A]
        s = sw[few] / np.sqrt(sw[few] @ sw[few])
        W = [a * s[:, None] for a in A]
        self.var = {}
        for a in range(len(L)):
            for b in range(a, len(L)):
                V = (W[a] * A[a]).T @ (W[b] * A[b]) - (W[a].T @ W[b]) ** 2
                self.var[a, b] = np.maximum(V, 0.2)
        self.near = C[np.ix_(keep, keep)] > 0.85
        self.S = None

    def run(self, r):
        n, A = len(r), self.A
        rw = (r * self.sw * np.sqrt(n / (r @ r)))[:, None].astype(F)
        S = np.zeros((len(self.keep),) * 2, F)
        for (a, b), var in self.var.items():
            R = A[a] * rw
            T = R.T @ A[b]
            T *= T
            T /= np.maximum(
                var, np.square(R).T @ np.square(A[b])
            )  # products can rest on few rows, some with outlying residuals
            T = np.maximum(T - 1, 0)
            S += T if a == b else T + T.T
        S[self.near] = 0
        self.S = np.triu(S, 1)

    def top(self, k, own=None):
        S = self.S
        if own is not None:  # add what each column shows by itself
            o = own.astype(F)
            S = np.where(S > 3, S + o[:, None] + o[None, :], 0)
        m = min(k, S.size - 1)
        idx = np.argpartition(S.ravel(), -m)[-m:]
        idx = idx[np.argsort(-S.ravel()[idx])]
        i, j = np.unravel_index(idx[S.ravel()[idx] > 0], S.shape)
        return self.keep[i], self.keep[j]


def _representatives(C, order, thr):
    alive = np.ones(len(C), bool)
    out = []
    for j in order:
        if alive[j]:
            out.append(j)
            alive[C[j] > thr] = False
    return np.array(out)


def _pair_block(L, i, j, w, sw, center):
    """Orthonormal functions of each pair, times root weight: own shapes of i and j, then what only the product adds."""
    own = [L[0][:, i], L[0][:, j], L[1][:, i], L[1][:, j]]
    A = _orth(own + [L[a][:, i] * L[b][:, j] for a in range(len(L)) for b in range(len(L))], w, 0.15, center, plain=2)
    return np.stack(A) * sw[None, :, None]


@njit_optional_cache(fastmath=True)
def _at(v, j, d, ci, cj, cf, cg):
    """Value of a vector over dictionary terms for a term (j < d) or for the scaled difference j - d."""
    if j < d:
        return float(v[j])
    m = j - d
    return float(v[ci[m]]) * cf[m] + float(v[cj[m]]) * cg[m]


@njit_optional_cache(fastmath=True)
def _enter(G, S, k, j, lam, A, W, u, v, h, ci, cj, cf, cg):
    """Add term j to a model of k terms. A: inverse of the terms' (ridged) cross-products, W: A times their rows of G,
    u: product of every term with what is left of the target, v: what is left of every term. Returns the error saved."""
    d = len(u)
    if j < d:
        h[:] = G[j]
    else:
        m = j - d
        f1, f2, g1, g2 = cf[m], cg[m], G[ci[m]], G[cj[m]]
        for t in range(d):
            h[t] = f1 * g1[t] + f2 * g2[t]
    uj = _at(u, j, d, ci, cj, cf, cg)
    left = _at(h, j, d, ci, cj, cf, cg) + lam
    gs = np.empty(k)
    for a in range(k):
        gs[a] = _at(h, S[a], d, ci, cj, cf, cg)
    for a in range(k):
        x = _at(W[a], j, d, ci, cj, cf, cg)
        A[a, k] = x
        left -= gs[a] * x
        f, wa = np.float32(gs[a]), W[a]
        for t in range(d):
            h[t] -= f * wa[t]
    left = max(left, 0.5 * lam)
    for a in range(k):
        f, wa = np.float32(A[a, k] / left), W[a]
        for t in range(d):
            wa[t] -= f * h[t]
        for b in range(k):
            A[a, b] += A[a, k] * A[b, k] / left
    for a in range(k):
        A[a, k] = -A[a, k] / left
        A[k, a] = A[a, k]
    A[k, k] = 1 / left
    f1, f2, wk = np.float32(1 / left), np.float32(uj / left), W[k]
    for t in range(d):
        x = h[t]
        wk[t] = x * f1
        u[t] -= f2 * x
        v[t] -= x * x * f1
    S[k] = j
    return uj * uj / left


@njit_optional_cache(fastmath=True)
def _leave(z0, S, own, k, a, A, W, u, v, ci, cj, cf, cg):
    """Remove the term at position a; the last one takes its place. Returns the rise in error."""
    d = len(u)
    b0 = 0.0
    for b in range(k):
        b0 += A[a, b] * _at(z0, S[b], d, ci, cj, cf, cg)
    aa = A[a, a]
    f1, f2, wa = np.float32(1 / aa), np.float32(b0 / aa), W[a]
    for t in range(d):
        x = wa[t]
        u[t] += f2 * x
        v[t] += x * x * f1
    for b in range(k):
        if b != a:
            f, wb = np.float32(A[b, a] / aa), W[b]
            for t in range(d):
                wb[t] -= f * wa[t]
    for b in range(k):
        if b != a:
            x = A[b, a] / aa
            for e in range(k):
                if e != a:
                    A[b, e] -= x * A[a, e]
    l = k - 1
    if a != l:
        W[a, :] = W[l]
        for b in range(k):
            A[a, b] = A[l, b]
        for b in range(k):
            A[b, a] = A[b, l]
        S[a], own[a] = S[l], own[l]
    return b0 * b0 / aa


@njit_optional_cache(fastmath=True)
def _factors(u, v, lam, half, rf, rho, gain, fac):
    """Bayes factor of each term given the model, mixed with the chance that it is off."""
    one, c2, c3, c4, c5 = np.float32(1), np.float32(1 / 2), np.float32(1 / 6), np.float32(1 / 24), np.float32(1 / 120)
    lim, step, third = np.float32(8), np.float32(1 / 16), np.float32(1 / 3)
    for k in range(len(u)):
        v[k] = max(v[k], lam[k])  # what is left of a term is never negative, whatever the rounding says
        x = u[k] * u[k] / v[k] * rf
        x = half * x * (one + x * (c2 + x * third))  # half * -log(1 - x), exact enough below the limit
        gain[k] = x
        t = min(x, lim) * step
        e = one + t * (one + t * (c2 + t * (c3 + t * (c4 + t * c5))))
        e = e * e
        e = e * e
        e = e * e
        e = e * e
        fac[k] = one - rho[k] + rho[k] * np.sqrt(lam[k] / v[k]) * e


@njit_optional_cache(fastmath=True, nogil=True)
def _tilt(a, w, p, n, t, side, start, need):
    """Extend one side of the Bernoulli likelihood profile to the requested score. A knot holds the standardized
    score, maximized gain, slope and curvature of the gain. The latter two follow by convex duality."""
    q0, fourth = 0.0, 0.0
    for i in range(len(a)):
        x, r = np.float64(a[i]), np.float64(p[i])
        v = w[i] * r * (1 - r) * x * x
        q0 += v
        fourth += v * x * x
    if q0 == 0:
        t[:] = 0
        return TILTS
    scale = np.sqrt(n * q0)
    b = t[2, start - 1] / scale if start else 0.0
    for g in range(start, TILTS):
        # Bound the rms logit change where the curvature lies, in either direction. Expand geometrically
        # once the rows with the largest loadings have saturated; the opposite tail may be much further out.
        b += max(0.3 * np.sqrt(q0 / fourth), b / 10)
        score, gain, q = 0.0, 0.0, 0.0
        for i in range(len(a)):
            x = np.float64(a[i]) * (1 - 2 * side)
            # Reflect positive steps to avoid overflow. r is the probability of the outcome made less
            # likely by the step. d is its Bernoulli normalizer. The gain at this score is the KL divergence.
            r = np.float64(p[i])
            if x > 0:
                r = 1 - r
            u = b * abs(x)
            e = np.exp(-u)
            d = 1 - r + r * e
            v = r * e / d
            score += w[i] * abs(x) * (r - v)
            gain += w[i] * (-np.log(d) - u * v)
            q += w[i] * x * x * v * (1 - v)
        z = n * score / scale
        t[0, g] = z
        t[1, g] = max(n * gain, 0.0)
        t[2, g] = b * scale
        t[3, g] = q0 / max(q, 1e-30)
        if q < 1e-12 * q0:
            t[0, g + 1 :] = z
            t[1, g + 1 :] = t[1, g]
            return TILTS
        if z >= need:
            return g + 1
    return TILTS


@njit_optional_cache(nogil=True)
def _tilts(B, sw, w, p, n):
    """Profiles for all functions in B, which are times root weight sw."""
    out = np.empty((B.shape[1], 2, 4, TILTS))
    for j in range(B.shape[1]):
        for side in range(2):
            _tilt(B[:, j] / sw, w, p, n, out[j, side], side, 0, np.inf)
    return out


@njit_optional_cache(nogil=True)
def _worth(table, z, length=TILTS):
    """Gain relative to the quadratic approximation. Interpolate the convex dual with its known slopes and
    curvatures. A working score beyond the possible range gets at most the gain at the end of the profile."""
    if z == 0:
        return 1.0
    t = table[0 if z > 0 else 1]
    z = abs(z)
    lo, hi = 0, length
    while lo < hi:
        mid = (lo + hi) // 2
        if t[0, mid] < z:
            lo = mid + 1
        else:
            hi = mid
    if lo == length:
        return 2 * t[1, lo - 1] / (z * z)
    x, y, slope, curve = 0.0, 0.0, 0.0, 1.0
    if lo:
        x, y, slope, curve = t[0, lo - 1], t[1, lo - 1], t[2, lo - 1], t[3, lo - 1]
    h = t[0, lo] - x
    u = (z - x) / h
    v = 1 - u
    gain = (y * (1 + 3 * u + 6 * u * u) + h * u * (slope * (1 + 3 * u) + 0.5 * h * u * curve)) * v**3
    gain += (t[1, lo] * (1 + 3 * v + 6 * v * v) - h * v * (t[2, lo] * (1 + 3 * v) - 0.5 * h * v * t[3, lo])) * u**3
    # A convex gain lies between its tangent and its chord, including at saturation.
    return 2 * min(y * v + t[1, lo] * u, max(gain, y + slope * h * u)) / (z * z)


@njit_optional_cache(inline="always")
def _correction(table, seen, limit, j, z, B, P, sw, w, p, n, ci, cj, cf, cg):
    """Cache only the directions and score ranges actually visited in this chain."""
    side = int(z < 0)
    count = seen[j, side]
    if count == 0 or (count < TILTS and abs(z) > table[j, side, 0, count - 1]):
        q = j - B.shape[1] - P.shape[1]
        if q >= 0:
            a = cf[q] * B[:, ci[q]] + cg[q] * B[:, cj[q]]
        elif j < B.shape[1]:
            a = B[:, j]
        else:
            a = P[:, j - B.shape[1]]
        a = a / sw
        # Calibrate at the intercept, so recenter even the functions built using working weights.
        mu, mean, lower, upper = 0.0, 0.0, np.inf, -np.inf
        for i in range(len(a)):
            mu += w[i] * p[i]
            mean += w[i] * a[i]
            lower, upper = min(lower, a[i]), max(upper, a[i])
        a = a - np.float32(mean)
        if count == 0:
            # A working score can exceed the range possible with these class counts. The sum over
            # cases equals minus the sum over controls. Bound both using the opposing extremes.
            var = 0.0
            for i in range(len(a)):
                var += w[i] * a[i] * a[i]
            scale = np.sqrt(n / max(mu * (1 - mu) * var, 1e-30))
            limit[j, 0] = scale * min(mu * (upper - mean), (1 - mu) * (mean - lower))
            limit[j, 1] = scale * min(mu * (mean - lower), (1 - mu) * (upper - mean))
        count = _tilt(a, w, p, n, table[j, side], side, count, abs(z))
        seen[j, side] = count
    used = min(abs(z), max(limit[j, side], 0.0))
    return _worth(table[j], np.sign(z) * used, count) * (used / z)**2


@njit_optional_cache(inline="always")
def _score_noise(rss, least, binary):
    """Only measured targets propagate the historical 1% bound. Binary updates need the raw error back."""
    denom = max(rss, least)
    return (rss if binary else denom), denom


@njit_optional_cache(fastmath=True, nogil=True)
def _gibbs(
    G,
    z0,
    yy,
    n,
    start,
    size,
    kind,
    first,
    second,
    decay,
    rho,
    term,
    trust,
    alive,
    lognum,
    vote,
    cap,
    steps,
    burn,
    seed,
    GRID,
    ci,
    cj,
    cf,
    cg,
    cp,
    labels,
):
    """Gibbs sampler over sets of effects; their sizes are integrated out, so effects that overlap make room for each
    other. A step takes a random effect out (or none) and draws one (or none) from the whole dictionary given the rest.
    Every fifth step also considers the differences of correlated columns. labels: for a yes/no target, the smallest error
    that counts as noise and the inputs for profiling lines, shapes and differences. It is None for a
    measured target, and the compiler then leaves these parts out."""
    np.random.seed(seed)
    U, d, T, M = len(size), len(z0), len(lognum), len(ci)
    kmax = cap + 14
    A, W = np.zeros((kmax, kmax)), np.zeros((kmax, d), np.float32)
    S, own = np.zeros(kmax, np.int64), np.zeros(kmax, np.int64)
    u, v, h = np.zeros(d, np.float32), np.zeros(d, np.float32), np.zeros(d, np.float32)
    lam, half = np.zeros(d, np.float32), 0.5 * n
    gain, fac = np.zeros(d, np.float32), np.zeros(d, np.float32)
    units, inside, busy = np.zeros(kmax, np.int64), np.zeros(U, np.bool_), np.zeros(d, np.bool_)
    pr = np.zeros(U)
    big, lp = np.zeros(U, np.int64), np.zeros(U)
    keep, cl, cx = np.zeros(M, np.int64), np.zeros(M), np.zeros(M)
    imp, pip, coef, cimp, cpip = np.zeros(U), np.zeros(U), np.zeros(d), np.zeros(M), np.zeros(M)
    p = first.max() + 1  # columns; here: how likely each has a role, or a line or curve, in this draw
    role, alone, here, lone = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    tau = np.full(3, 0.016)  # the two kinds of pair share one effect size
    few = np.array(
        [0.5, 0.2, 0.1, 0.1, 0.2]
    )  # lines, curves, two kinds of pair, differences: many tables have no interactions
    many = np.array([10.0, 1.0, 0.5, 0.5, 5.0])  # expected number of each kind
    nt = term.max() + 1
    rho0 = np.zeros(nt)
    for t in range(d):
        rho0[term[t]] = max(rho0[term[t]], rho[t])
    twin = 0
    for i in range(U):
        twin += kind[i] == 3
    off, inv = np.ones(U), np.ones(U)
    alive = alive.copy()
    least = LEFT * yy
    if labels is not None:
        known, P, B, sw, w, p1 = labels
        least = max(least, known)
        limit = np.empty((d + M, 2))
        seen = np.zeros((d + M, 2), np.int64)
        # Keep the first knots together. Most directions never need the pages holding the tails.
        table = np.empty((TILTS, d + M, 2, 4)).transpose(1, 2, 3, 0)
    k = nu = nd = kept = 0  # terms, effects and differences in the model
    rss = yy
    for it in range(steps):
        if it % 60 == 0:  # noise, effect sizes and how common each kind is, given the model; then rebuild it exactly
            cnt = np.zeros(T)
            for q in range(nu):
                cnt[4 if units[q] >= U else kind[units[q]]] += 1
            for t in range(T):
                if it > 0:
                    many[t] = np.random.gamma(few[t] + cnt[t], 1.0) / 1.1 + 1e-9
                many[t] = min(many[t], 0.25 * np.exp(lognum[t]))  # never more than a quarter of the candidates
            if k > 0:
                s2 = max(rss, least) / (2 * np.random.gamma(n / 2, 1.0))
                b = np.zeros(k)
                Lo = np.linalg.cholesky(A[:k, :k] + 1e-9 * np.eye(k))
                for a in range(k):
                    for e in range(k):
                        b[a] += A[a, e] * _at(z0, S[e], d, ci, cj, cf, cg)
                    x = np.random.normal() * np.sqrt(s2)
                    for e in range(a, k):
                        b[e] += Lo[e, a] * x
                for t in range(3):
                    ll = np.zeros(len(GRID))
                    for q in range(len(GRID)):
                        for a in range(k):
                            if (0 if S[a] >= d else min(kind[own[a]], 2)) == t:
                                x = s2 * n * GRID[q] * (1.0 if S[a] >= d else decay[S[a]])
                                ll[q] -= 0.5 * np.log(x) + 0.5 * b[a] ** 2 / x
                    ll = np.exp(ll - ll.max())
                    r = np.random.random() * ll.sum()
                    for q in range(len(GRID)):
                        r -= ll[q]
                        if r < 0:
                            tau[t] = GRID[q]
                            break
            yes, no = trust * rho0 + 0.05, trust * (1 - rho0) + 0.05  # learn which terms effects here tend to use
            for q in range(nu):
                if units[q] < U:
                    for t in range(start[units[q]], start[units[q]] + size[units[q]]):
                        if G[t, t] > 0.5:
                            no[term[t]] += 1
            for a in range(k):
                if S[a] < d:
                    yes[term[S[a]]] += 1
                    no[term[S[a]]] -= 1
            for t in range(1, nt):
                x = np.random.gamma(yes[t], 1.0) + 1e-9
                x = min(max(x / (x + np.random.gamma(no[t], 1.0)), 0.02), 0.95)
                yes[t] = x
            for t in range(d):
                if rho[t] > 0 and term[t] > 0:
                    rho[t] = yes[term[t]]
            for i in range(U):
                off[i] = 1.0
                for t in range(start[i], start[i] + size[i]):
                    off[i] *= 1 - rho[t] if G[t, t] > 0.5 else 1.0
                if off[i] > 0.999:
                    alive[i] = False
                inv[i] = 1 / max(1 - off[i], 1e-6)
            for i in range(U):
                for t in range(start[i], start[i] + size[i]):
                    lam[t] = 1 / (n * tau[min(kind[i], 2)] * decay[t])
            for t in range(d):
                u[t] = z0[t]
                v[t] = G[t, t] + lam[t]
            rss = yy
            for a in range(k):
                j = S[a]
                rss -= _enter(G, S, a, j, lam[j] if j < d else 1 / (n * tau[0]), A, W, u, v, h, ci, cj, cf, cg)
        full = M > 0 and it % 5 == 4
        note = it >= burn and it % 5 == 4
        c = nu if full else nu - nd
        if c > 0 and np.random.random() < 0.6:
            q = np.random.randint(nu)
            while not full and units[q] >= U:
                q = np.random.randint(nu)
            i = units[q]
            nu -= 1
            c -= 1
            units[q] = units[nu]
            for a in range(k - 1, -1, -1):
                if own[a] == i:
                    rss += _leave(z0, S, own, k, a, A, W, u, v, ci, cj, cf, cg)
                    k -= 1
            if i >= U:
                busy[ci[i - U]] = busy[cj[i - U]] = False
                nd -= 1
            else:
                inside[i] = False
                if kind[i] >= 2:
                    inside[i + twin if kind[i] == 2 else i - twin] = False
        rss, denom = _score_noise(rss, least, labels is not None)
        rf = np.float32(1 / denom)
        base = np.log(1.5 / (c + 1.0)) if k < cap else -1e9
        _factors(u, v, lam, np.float32(half), rf, rho, gain, fac)
        if labels is not None:
            for t in range(d):
                if gain[t] > 1:
                    zscore = u[t] * np.sqrt(n / (v[t] * denom))
                    ratio = _correction(table, seen, limit, t, zscore, B, P, sw, w, p1, n, ci, cj, cf, cg)
                    gain[t] = 0.5 * zscore**2 * ratio
                    fac[t] = 1 - rho[t] + rho[t] * np.sqrt(lam[t] / v[t]) * np.exp(min(gain[t], 80.0))
        each = np.exp(base + np.log(many) - lognum)
        tot, m, nbig = 0.0, 0.0, 0  # weights are exp(log weight - m); m stays 0 unless some unit is very strong
        for i in range(U):
            pr[i] = 0.0
            if inside[i] or not alive[i]:
                continue
            f, strong = 1.0, False
            for t in range(start[i], start[i] + size[i]):
                strong |= gain[t] > 8
                f *= fac[t]
            if strong:
                x = base + np.log(many[kind[i]]) - lognum[kind[i]] + np.log(inv[i] * vote[i])
                for t in range(start[i], start[i] + size[i]):
                    if gain[t] > 8:
                        if labels is None:
                            g = -half * np.log(max(1 - float(u[t]) * u[t] / v[t] / denom, 1e-12)) + 0.5 * np.log(
                                lam[t] / v[t]
                            )
                            gain[t] = g - 0.5 * np.log(lam[t] / v[t])
                        else:
                            g = gain[t] + 0.5 * np.log(lam[t] / v[t])
                        x += np.log(rho[t]) + g if g > 30 else np.log(1 - rho[t] + rho[t] * np.exp(g))
                    else:
                        x += np.log(fac[t])
                lp[nbig], big[nbig] = x, i
                nbig += 1
                m = max(m, x)
            else:
                pr[i] = max(f - off[i], 1e-30) * inv[i] * each[kind[i]] * vote[i]
                tot += pr[i]
        if m > 0:
            x = np.exp(-m)
            tot *= x
            for i in range(U):
                pr[i] *= x
        for q in range(nbig):
            pr[big[q]] = np.exp(lp[q] - m)
            tot += pr[big[q]]
        tot += np.exp(-m)
        nk, ctot = 0, 0.0
        if full:
            c0, l = base + np.log(many[4]) - lognum[4] - m, 1 / (n * tau[0])
            pre, need = np.float32(half / denom / 0.7), np.float32(np.log(tot) - 8 - c0)
            for q in range(M):
                x_ = cf[q] * u[ci[q]] + cg[q] * u[cj[q]]
                if pre * x_ * x_ + cp[q] > need and not busy[ci[q]] and not busy[cj[q]]:
                    e = 1.0 + l
                    for a in range(k):
                        z = S[a]
                        if z < d:
                            g = cf[q] * G[z, ci[q]] + cg[q] * G[z, cj[q]]
                        else:
                            z -= d
                            g = cf[z] * (cf[q] * G[ci[z], ci[q]] + cg[q] * G[ci[z], cj[q]]) + cg[z] * (
                                cf[q] * G[cj[z], ci[q]] + cg[q] * G[cj[z], cj[q]]
                            )
                        e -= g * (cf[q] * W[a, ci[q]] + cg[q] * W[a, cj[q]])
                    if e < 1.05 * l:
                        continue
                    x = min(float(x_) * x_ / e / denom, 1 - 1e-12)
                    if labels is not None and half * x > 1:
                        zscore = np.sign(x_) * np.sqrt(n * x)
                        ratio = _correction(table, seen, limit, d + q, zscore, B, P, sw, w, p1, n, ci, cj, cf, cg)
                        x = c0 + cp[q] + half * x * ratio + 0.5 * np.log(l / e)
                    else:
                        x = c0 + cp[q] - half * np.log(1 - x) + 0.5 * np.log(l / e)
                    keep[nk], cl[nk], cx[nk] = q, x, x_ / e
                    nk += 1
            m = max(0.0, cl[:nk].max()) if nk > 0 else 0.0
            if m > 0:  # some difference is stronger than everything so far
                x = np.exp(-m)
                tot *= x
                for i in range(U):
                    pr[i] *= x
            for q in range(nk):
                cl[q] = np.exp(cl[q] - m)
                ctot += cl[q]
        both = tot + ctot
        if note:  # credit every candidate with its chance, not only the one drawn
            kept += 1
            here[:] = 0
            lone[:] = 0
            for i in range(U):
                if pr[i] > 1e-6 * both:
                    x = pr[i] / both
                    pip[i] += x
                    here[first[i]] += x
                    if second[i] < 0:
                        lone[first[i]] += x
                    else:
                        here[second[i]] += x
                    for t in range(start[i], start[i] + size[i]):
                        g = rho[t] * np.exp(min(gain[t], 600.0)) * np.sqrt(lam[t] / v[t])
                        imp[i] += x * g / (1 - rho[t] + g) * (u[t] / v[t]) ** 2
            for q in range(nk):
                x = cl[q] / both
                cpip[keep[q]] += x
                cimp[keep[q]] += x * cx[q] ** 2
                here[ci[keep[q]]] += x
                here[cj[keep[q]]] += x
            for q in range(nu):  # effects that stay in the model
                i = units[q]
                if i >= U:
                    here[ci[i - U]] = here[cj[i - U]] = 1
                elif second[i] < 0:
                    here[first[i]] = lone[first[i]] = 1
                else:
                    here[first[i]] = here[second[i]] = 1
            for i in range(p):
                role[i] += min(here[i], 1.0)
                alone[i] += min(lone[i], 1.0)
        r = np.random.random() * both
        new = -1
        if r < ctot:
            for q in range(nk):
                r -= cl[q]
                if r < 0:
                    new = U + keep[q]
                    break
        else:
            r -= ctot
            for i in range(U):
                r -= pr[i]
                if r < 0:
                    new = i
                    break
        if new >= U:
            q = new - U
            busy[ci[q]] = busy[cj[q]] = True
            nd += 1
            rss -= _enter(G, S, k, d + q, 1 / (n * tau[0]), A, W, u, v, h, ci, cj, cf, cg)
            own[k] = new
            k += 1
        elif new >= 0:
            inside[new] = True
            if kind[new] >= 2:
                inside[new + twin if kind[new] == 2 else new - twin] = True
            s, on = start[new], np.zeros(size[new], np.bool_)
            for t in range(size[new]):
                g = rho[s + t] * np.exp(min(gain[s + t], 600.0)) * np.sqrt(lam[s + t] / v[s + t])
                fac[s + t] = g / (1 - rho[s + t] + g)
            for _ in range(200):
                for t in range(size[new]):
                    on[t] = G[s + t, s + t] > 0.5 and np.random.random() < fac[s + t]
                if on.any():
                    break
            for t in range(size[new]):
                if on[t]:
                    rss -= _enter(G, S, k, s + t, lam[s + t], A, W, u, v, h, ci, cj, cf, cg)
                    own[k] = new
                    k += 1
        if new >= 0:
            units[nu] = new
            nu += 1
        if note:
            for q in range(nu - (new >= 0)):
                if units[q] < U:
                    pip[units[q]] += 1
                else:
                    cpip[units[q] - U] += 1
            for a in range(k):
                x = 0.0
                for e in range(k):
                    x += A[a, e] * _at(z0, S[e], d, ci, cj, cf, cg)
                if S[a] < d:
                    coef[S[a]] += x
                    if own[a] != new:
                        imp[own[a]] += x * x
                else:
                    q = S[a] - d
                    coef[ci[q]] += x * cf[q]
                    coef[cj[q]] += x * cg[q]
                    if own[a] != new:
                        cimp[q] += x * x
    return imp / kept, pip / kept, coef / kept, cimp / kept, cpip / kept, role / kept, alone / kept


def _coverage(C, m, pk, mp, k):
    """Greedy ranking by expected credit: near-duplicates share it, a pair needs both columns (half earns a quarter)."""
    p = len(C)
    top = np.argsort(-m, kind="stable")[:300]
    big = np.argsort(-mp, kind="stable")[:600]
    big = big[mp[big] > 1e-4 * (m.sum() + mp.sum())]
    pk, mp = pk[big], mp[big]
    cols = np.unique(np.concatenate([top, pk.ravel()]))
    credit = C[np.ix_(cols, cols)].astype(np.float64)
    credit = np.where(credit > DUPLICATE, credit * credit, 0)
    np.fill_diagonal(credit, 1)
    at = np.zeros(p, np.int64)
    at[cols] = np.arange(len(cols))
    one = np.zeros(len(cols))
    one[at[top]] = m[top]
    rank = cols[_greedy(credit, one, at[pk[:, 0]], at[pk[:, 1]], mp, min(k, len(cols)))]
    if len(rank) < min(k, p):
        rest = np.argsort(-m, kind="stable")
        rank = np.concatenate([rank, rest[~np.isin(rest, rank)]])[: min(k, p)]
    return rank


@njit_optional_cache(fastmath=True)
def _greedy(credit, m, pi, pj, mp, k):
    c, P = len(m), len(mp)
    got = np.zeros(c)  # credit already earned for each possible real column
    left = np.ones(c, np.bool_)
    gain = np.zeros(c)
    rank = np.empty(k + 1, np.int64)
    r = 0
    while r < k:
        for a in range(c):
            v = 0.0
            for b in range(c):
                x = credit[a, b] - got[b]
                if x > 0:
                    v += x * m[b]
            gain[a] = v
        for q in range(P):
            gi, gj = got[pi[q]], got[pj[q]]
            now = 0.25 * max(gi, gj) + 0.75 * min(gi, gj)
            for a in range(c):
                ni, nj = max(credit[a, pi[q]], gi), max(credit[a, pj[q]], gj)
                gain[a] += (0.25 * max(ni, nj) + 0.75 * min(ni, nj) - now) * mp[q]
        best, one = -1.0, -1
        for a in range(c):
            if left[a] and gain[a] > best:
                best, one = gain[a], a
        two = -1
        for q in range(P):  # both columns of a pair at once, value per slot
            i, j = pi[q], pj[q]
            if left[i] and left[j]:
                gi, gj = got[i], got[j]
                v = gain[i] + gain[j]
                if max(gi, gj) < 0.5:
                    v += 0.5 * mp[q] * (1 - 0.25 * max(gi, gj) - 0.75 * min(gi, gj))
                if 0.5 * v > best:
                    best = 0.5 * v
                    one, two = (i, j) if gain[i] >= gain[j] else (j, i)
        if one < 0:
            break
        for a in (one, two):
            if a >= 0:
                rank[r] = a
                r += 1
                left[a] = False
                for b in range(c):
                    got[b] = max(got[b], credit[a, b])
    return rank[: min(r, k)]


def _votes(G, live):
    """Prior weight of each column (average 1). Near-copies of one measurement would otherwise get a vote each."""
    p = len(live)
    r = np.abs(G[:p, :p])
    v = np.where(live, np.maximum((np.where(r > NEAR, r, 0) ** 10).sum(1), 1) ** -SHARE, 0)
    return np.maximum(v / v[live].mean(), 1e-6)


def _plain(p, live, votes):
    """The sampler's description of a dictionary of straight lines only."""
    one = np.ones(p, F)
    return dict(
        start=np.arange(p),
        size=np.ones(p, np.int64),
        kind=np.zeros(p, np.int64),
        first=np.arange(p),
        second=np.full(p, -1),
        decay=one,
        rho=one.copy(),
        term=np.zeros(p, np.int64),
        alive=live.copy(),
        vote=votes,
        lognum=np.log(np.full(5, max(live.sum(), 2.0))),
    )


def _differences(G, live, votes):
    """Scaled differences of correlated columns. The closer two columns are, the better they hide each other."""
    p = len(live)
    aR = np.abs(G[:p, :p])
    i, j = np.nonzero(np.triu((aR > PAIR_R) & (aR < 0.9995), 1) & live[:, None] & live[None, :])
    r = aR[i, j]
    if len(i) > MOST:
        o = np.sort(np.argpartition(-r, MOST)[:MOST])
        i, j, r = i[o], j[o], r[o]
    f = 1 / np.sqrt(2 - 2 * r)
    pr = POWER * np.log(r) + np.log(votes[i] * votes[j])
    if len(i):
        pr = pr - np.log(np.mean(np.exp(pr)))
    return dict(
        i=i.astype(np.int64),
        j=j.astype(np.int64),
        f=f.astype(F),
        g=(-np.sign(G[i, j]) * f).astype(F),
        prior=pr.astype(F),
    )


def _blur(G):
    """Scaled differences of near-copies magnify rounding: a little noise in every column keeps them safe."""
    G[np.diag_indices(len(G))] += BLUR
    return G


def _draw(G, z0, yy, neff, D, V, sweeps, seed, labels):
    lognum = D["lognum"].copy()
    lognum[4] = np.log(max(len(V["i"]), 2))
    return _gibbs(
        G,
        z0.astype(F),
        float(yy),
        float(neff),
        D["start"],
        D["size"],
        D["kind"],
        D["first"],
        D["second"],
        D["decay"],
        D["rho"].copy(),
        D["term"],
        TRUST,
        D["alive"],
        lognum,
        D["vote"],
        MOST_TERMS,
        STEPS * sweeps,
        STEPS * sweeps // 4,
        seed,
        GRID,
        V["i"],
        V["j"],
        V["f"],
        V["g"],
        V["prior"],
        labels,
    )


def _lines(Z, noise, n, labels):
    """Columns after the noise model with their cross-products and differences. Z: columns before it, n: rows they are
    worth, labels: for a yes/no target, weight of every row and its chance."""
    sw = np.sqrt(noise.w)
    A = noise(Z)
    sd = np.sqrt(noise.w @ (A * A))
    # the filter for lingering noise leaves little of a steady column, but of the noise around it as well
    live = sd > (0.005 if noise.linger else 0.05 if noise.maps else 1e-6)
    scale = np.where(live, 1 / np.maximum(sd, 1e-9), 0).astype(F)
    A = A * scale * sw[:, None]
    G = _cross(A, A)
    votes = _votes(G, live)
    if labels:
        labels = 0.0, np.empty((len(A), 0), F), A, sw, *labels
    return dict(A=A, G=G, V=_differences(G, live, votes), live=live, votes=votes, scale=scale, labels=labels)


def _linear(Z, y, noise, neff, seed, labels):
    """Short fit of lines and differences. y: target after the noise model."""
    n = max(neff - noise.lost, 0.1 * neff)
    M = _lines(Z, noise, n, labels)
    A, live, votes = M["A"], M["live"], M["votes"]
    v = (y * np.sqrt(noise.w)).astype(F)
    D = _plain(len(live), live, votes)
    o = _draw(_blur(M["G"].copy()), _cross(A, v), v @ v, n, D, M["V"], 60, seed, M["labels"])
    return M | dict(
        line=o[1],
        diff=o[4],
        coef=o[2],
        fitted=Z @ (o[2] * M["scale"]).astype(F),
        inner=A @ o[2].astype(F),
    )


def _shared_noise(Z, y, w, spread, neff, codes, follows, seed, labels):
    """Rows of one entity (or time stamp) can share noise, which makes useless columns look useful; but real columns can
    also differ mostly between entities. So fit twice, from "all shared" and from "none shared", re-judge the noise from
    what each fit leaves over, and keep the version that explains the target better for its size."""
    best = None
    for start in (1.0, 0.0) if codes else (0.0,):
        T = Noise(w, codes, [np.full(u.max() + 1, start) for u in codes])
        if w @ T(y) ** 2 < 1e-9 * (w @ (y - w @ y) ** 2):  # labels that tell the target exactly leave nothing to fit
            continue
        for _ in range(2):
            o = _linear(Z, T(y), T, neff, seed, labels)
            T = _judge(y - o["fitted"], codes, follows, w, spread)
        e = T(y - o["fitted"])
        fit = (
            T.volume
            - 0.5 * neff * np.log(w @ (e * e))
            - (o["line"].sum() + o["diff"].sum()) * (np.log(Z.shape[1]) + 0.5 * np.log(neff))
        )
        if best is None or fit > best[0]:
            best = fit, T
    return best[1]


def _codes(labels):
    out = []
    for g in labels:
        if g is not None:
            u = np.unique(g, return_inverse=True)[1]
            if 5 <= u.max() + 1 < len(u) / 3:
                out.append(u)
    return out


class Target:
    """The target as the sampler should see it, given what is already explained: outlying noise pulled in, or, for a
    yes/no target, the response of a logistic fit."""

    def __init__(self, y, w):
        self.many = len(np.unique(y)) > 2  # otherwise a yes/no target
        self.y, self.w, self.sure = y, w, None
        if self.many:
            mid = np.median(y)
            c = FIRST_CLIP * 1.4826 * np.median(np.abs(y - mid))
            self.first = np.clip(y, mid - c, mid + c) if c > 0 else y
        else:
            # Give both codings exactly the same floating-point path, even when the classes tie.
            self.u = (y != y[0]).astype(np.float64)
            if w @ self.u > 0.5:
                self.u = 1 - self.u
            self.first = self.u
            self.mu = float(w @ self.u)
            self.even = self.mu * (1 - self.mu)  # noise of a row if all have the same chance; the most is 1/4

    def given(self, f, noise):
        """Measured target. f: what is explained so far, after the noise model."""
        r = noise(self.y) - f  # shared shocks go first: bent by the taming, they could no longer be subtracted
        return noise.centred(f + (_tame(r) if self.sure is None else _tame(r * self.sure) / self.sure))

    def logistic(self, B, size):
        """Logistic regression on functions B, each held back by a normal prior as wide as its size in the search that
        found it. Returns the logit of every row."""
        n, B = 1 / (self.w @ self.w), np.column_stack([np.ones(len(self.w)), B])
        hold = np.r_[0, 1 / np.square(size, dtype=np.float64)]
        b = np.r_[np.log(self.mu / (1 - self.mu)), np.zeros(len(size))]

        def loss(b):
            f = B @ b
            return n * (self.w @ (np.logaddexp(0, f) - self.u * f)) + 0.5 * (hold @ (b * b))

        now, gain = loss(b), np.inf
        while gain > 1e-3:
            p = expit(B @ b)
            H = (B * (n * self.w * p * (1 - p))[:, None]).T @ B + np.diag(hold + 1e-9)
            step = np.linalg.solve(H, n * (B.T @ (self.w * (self.u - p))) - hold * b)
            while (gain := now - loss(b + step)) < 0 and np.abs(step).max() > 1e-6:
                step = step / 2
            if gain > 0:
                b, now = b + step, now - gain
        return B @ b

    def intercept(self, f):
        """Set the intercept of the posterior mean on the logit scale to match the weighted label count."""
        shift = brentq(lambda d: self.w @ expit(f + d) - self.mu, -f.max() - 50, -f.min() + 50)
        return f + shift

    def weigh(self, f, pilot, n):
        """The working response has noise variance v/h² under a Bernoulli model with variance v and bounded
        curvature h. Use its weighted mean as a reference. The squared imbalance of the two classes gives
        the fraction to retain, from zero at balance to one when a handful of labels determines the scale."""
        self.p = expit(np.clip(f, -8, 8))
        v = self.p * (1 - self.p)
        self.noise = np.maximum(v, 0.12 * self.even)
        known = (self.w @ (v / self.noise)) / (self.w @ self.noise)
        # The fitted probabilities can be much more extreme than the class split. Discount the apparent
        # separation by the noise a search can explain (about 2 log p per effect) before raising the floor.
        effects = pilot["line"].sum() + pilot["diff"].sum()
        optimism = 2 * effects * np.log(max(2, pilot["live"].sum())) / n
        self.least = max(1 - 4 * self.even, 1 - 4 * (self.w @ v) - optimism) * known

    def response(self, f):
        return f + (self.u - expit(np.clip(f, -8, 8))) / self.noise


def _build(X, y, w, groups, time, seed):
    rows, follows = np.flatnonzero(w > 0), None
    measured = len(np.unique(y[rows])) > 2
    if groups is not None:  # rows of an entity next to each other, in order of time
        rows = rows[np.lexsort((rows if time is None else time[rows], groups[rows]))]
        groups = groups[rows]
        follows = np.r_[False, groups[1:] == groups[:-1]]
        follows = follows if follows.mean() > 0.5 and time is not None else None
    elif time is not None and len(np.unique(time[rows])) > len(rows) / 2 and measured:  # one long series
        rows = rows[np.lexsort((rows, time[rows]))]
        follows = np.arange(len(rows)) > 0
    time = None if time is None else time[rows]
    X, y, w = X[rows], y[rows], w[rows]
    w = w / w.sum()
    neff = float(1 / (w @ w))
    n, p = X.shape
    Z, far, tail = _prep(X, w.astype(F))
    if not measured:  # Orient the rank and product dictionaries consistently under sign reversals.
        sign = np.where(Z[np.abs(Z).argmax(0), np.arange(p)] < 0, F(-1), F(1))
        Z *= sign
        tail *= sign[far]
    target, codes = Target(y, w), _codes((groups, time))
    w = w.astype(F)
    labels = None if target.many else (w, np.full(n, target.mu, F))

    def begin(spread, neff):
        noise = Noise(w)
        if codes or follows is not None:
            noise = _shared_noise(Z, target.first, w, spread, neff, codes, follows, seed + 1, labels)
        return noise, _linear(Z, noise(target.first), noise, neff, seed + 2, labels)

    noise, pilot = begin(np.ones(n), neff)
    if target.many and w.max() > 1.001 * w.min():
        spread = _variances(noise(target.y) - noise(pilot["fitted"]), w.astype(np.float64))
        neff = float(1 / (np.square(w, dtype=np.float64) @ spread))  # all rows if the noise follows the weights
        target.sure = 1 / np.sqrt(spread)
        noise, pilot = begin(spread, neff)
    fitted, neff = pilot["inner"], max(neff - noise.lost, 0.1 * neff)
    if target.many:
        y = target.given(noise(pilot["fitted"]), noise)
    else:
        shares, rows = [m[3] for m in noise.maps], COVER / min(target.mu, 1 - target.mu)
        # Posterior means already include the probability of use. Keep their shrinkage instead of
        # discarding weak effects a second time. Convert probability changes to log odds at the intercept.
        use = np.argsort(-np.abs(pilot["coef"]), kind="stable")[:MOST_TERMS]
        use = np.sort(use[pilot["coef"][use] != 0])
        f = target.logistic(Z[:, use] * pilot["scale"][use], pilot["coef"][use] / target.even)
        target.weigh(f, pilot, neff)
        noise = Noise((target.noise * w / (target.noise @ w)).astype(F), noise.codes, shares, noise.linger, follows, least=rows)
        pilot |= _lines(Z, noise, neff, labels)
        w, y, fitted = noise.w, noise(target.response(f)), noise(f) * np.sqrt(noise.w)
        pilot["labels"] = target.least / float(w @ (y * y)), *pilot["labels"][1:]
    sw = np.sqrt(w)
    scale = np.sqrt(w @ (y * y))
    y = (y / scale).astype(F)

    if noise.maps or noise.linger:
        own = _orth([Z], w)[0] * sw[:, None]
        C = np.abs(_cross(own, own))
    else:
        C = np.abs(pilot["G"])
    return dict(
        A=pilot["A"],
        G=pilot["G"],
        V=pilot["V"],
        labels=pilot["labels"],
        votes=pilot["votes"],
        live=pilot["live"],
        fitted=fitted / scale,
        line=pilot["line"],
        Z=Z,
        far=far,
        tail=tail,
        strong=np.zeros(p, bool),
        groups=groups,
        C=C,
        y=y * sw,
        scale=scale,
        target=target,
        w=w,
        sw=sw,
        center=noise,
        neff=neff,
        p=p,
        n=n,
    )


def _shapes(M, cols):
    """Orthonormal shapes of these columns after the noise model: line, then rank polynomials of growing degree. Fine
    shapes follow where they are needed: for strong columns whatever a product with a look-alike could imitate, and the
    values beyond the clipping."""
    z, w, strong = M["Z"][:, cols], M["w"], M["strong"][cols]
    P = _legendre(M["x"][cols].T, SHAPES - 1)
    out = _orth([z] + P, w, center=M["center"], plain=2)
    fine = np.zeros((FINE, *z.shape), F)
    need = strong | np.isin(cols, M["far"])
    if need.any():
        z, strong, tail = z[:, need], strong[need], np.zeros((len(z), need.sum()), F)
        far = np.isin(cols[need], M["far"])
        tail[:, far] = M["tail"][:, np.searchsorted(M["far"], cols[need][far])]
        r, a, b = np.clip(z, -4, 4), P[0][:, need], P[1][:, need]
        funcs = [f * strong for f in (a * r, b * r, r * r, z * z, z * z * z)] + [tail]
        fine[:, :, need] = _orth(funcs, w, 0.02, M["center"], done=[f[:, need] for f in out])
    return np.concatenate([np.stack(out), fine]) * M["sw"][None, :, None]


@njit_optional_cache("f4[:,::1](f4[:,:,::1],i8[::1],i8[::1],f4[::1],f4[::1],f8)", fastmath=True)
def _products(L, i, j, w, r, n):
    """For each pair of columns the mix of its products (functions, columns, rows) that fits r best."""
    out = np.zeros((len(i), L.shape[2]), np.float32)
    f = np.empty(L.shape[2], np.float32)
    for q in range(len(i)):
        for a in range(len(L)):
            for b in range(len(L)):
                x, y, m, v, z = L[a, i[q]], L[b, j[q]], np.float32(0), np.float32(0), np.float32(0)
                for t in range(len(f)):
                    f[t] = x[t] * y[t]
                    m += w[t] * f[t]
                    v += w[t] * f[t] * f[t]
                    z += r[t] * f[t]
                v = max(v - m * m, 0.1)
                if n * z * z > v:  # shapes within the noise do not count
                    c = np.float32(z / v * (1 - v / (n * z * z)))
                    for t in range(len(f)):
                        out[q, t] += c * f[t]
    return out


def _directions(B, r, n):
    """The mix of its functions that fits r best, for every candidate in a block (functions, rows, candidates)."""
    z = np.stack([b.T @ r for b in B])
    z *= np.maximum(1 - 1 / np.maximum(n * z * z, 1e-9), 0)
    return np.einsum("kij,kj->ij", B, z)


def _spread(D, r, n, most):
    """Order in which candidates should be listed, one direction each. Each pick is the direction that adds most to the
    picks before it, so look-alikes do not crowd out the rest."""
    D = D / np.maximum(np.sqrt((D * D).sum(0)), 1e-9)
    G, c = D.T @ D, D.T @ r
    left, V, out = np.where(G.diagonal() > 0.5, 1.0, 0.0), np.zeros((len(c), most)), []
    for k in range(min(most, len(c))):
        gain = np.where(left > 0.2, c * c / np.maximum(left, 0.2), 0)
        q = int(gain.argmax())
        if gain[q] * n < 4:
            break
        v = (G[:, q] - V[:, :k] @ V[q, :k]) / np.sqrt(left[q])
        c = c - v * c[q] / np.sqrt(left[q])
        V[:, k] = v
        left = left - v * v
        left[q] = 0
        out.append(q)
    return np.array(out, dtype=np.int64)


def _shortlist(M, r, old):
    """Columns whose curves, and pairs whose products, explain what is left over. Those the last models used stay."""
    live, sw, w, neff = np.flatnonzero(M["live"]), M["sw"], M["w"], M["neff"]
    if "x" not in M:
        M["x"] = _ranks(M["Z"])
    r = r / np.sqrt(r @ r)
    size = 0.02 * neff
    rough = _nested(
        _lbf_terms(neff * _bends(M["x"], M["center"].back(r * sw), w, SHAPES - 1), size)
    )  # each shape on its own, before the noise model
    if old is not None:
        rough[old["cs"]] += 1e3 * (old["prob"][1][old["cs"]] > 0.05)
    cs = live[np.argsort(-rough[live])[: 2 * CURVES]]
    B = _shapes(M, cs)
    shape = _nested(_lbf_terms(neff * np.stack([b.T @ r for b in B[1:]]) ** 2, size)) + 1e6 * (rough[cs] > 500)
    D, pk = [_directions(B[1:], r, neff)], []
    if len(live) > 1:
        if "scan" not in M:  # the most promising columns, one of each group of near-copies
            t = _lbf_terms(neff * (M["A"].T @ (M["y"] / np.sqrt(M["y"] @ M["y"]))) ** 2, size)
            order = live[np.argsort(-np.maximum(np.maximum(rough, t), 50 * M["line"])[live])]
            keep = _representatives(M["C"], order, 0.97)[:SCANNED]
            center = M["center"]
            funcs = (_legendre(M["x"][keep].T, 2) + [np.clip(M["Z"][:, keep], -4, 4)])[:FUNCS]
            M["L"] = after = _orth(funcs, w, center=center)
            if center.maps or center.linger:  # the products of a pair go through the noise model, not its factors
                M["L"] = _orth(funcs, w, center=Noise(w, least=center.least))
            M["scan"] = PairScan(after, sw, keep, M["C"])
            M["at"] = np.zeros(M["p"], np.int64)
            M["at"][keep] = np.arange(len(keep))
        scan, L = M["scan"], M["L"]
        scan.run(r)
        i, j = scan.top(4 * PRODUCTS)
        a, b = M["at"][i], M["at"][j]
        cols = np.unique(np.r_[a, b])
        D.append(
            _products(
                np.stack([l[:, cols].T for l in L]),
                np.searchsorted(cols, a),
                np.searchsorted(cols, b),
                w,
                M["center"].back(r * sw),
                neff,
            ).T
        )
        D[1] = M["center"](D[1]) * sw[:, None]
        pk = [(int(min(q)), int(max(q))) for q in zip(i, j)]
    first = _spread(np.hstack(D), r, neff, CURVES + PRODUCTS)
    c = len(cs)
    shape[first[first < c]] += 1e4 - np.arange((first < c).sum())
    top = np.argsort(-shape)[:CURVES]
    top = top[np.argsort(cs[top])]
    M["B"] = B[:, :, top]
    keys = {}
    if pk:
        if old is not None:
            keys = {tuple(q): 1 for q in old["pk"][old["prob"][2] > 0.05]}
        for q in [pk[q - c] for q in first if q >= c] + pk:
            if len(keys) >= PRODUCTS:
                break
            keys.setdefault(q, 1)
        own = sum(np.maximum(neff * ((r * sw) @ l) ** 2 - 1, 0) for l in L)
        for i, j in zip(*scan.top(SURFACES, own)):
            keys.setdefault((int(min(i, j)), int(max(i, j))), 1)
    return cs[top], np.array(list(keys), dtype=np.int64).reshape(-1, 2)


def _dictionary(M, cs, pk):
    """Lines, curves of columns cs and pairs pk, with their cross-products."""
    p, L, C, n, A, kc, nq = M["p"], M.get("L", []), M["C"], M["n"], M["A"], SHAPES + FINE, len(pk)
    kp = len(L) ** 2
    on = np.ones((len(cs), kc), bool)  # fine shapes that a column does not have are left out
    if len(cs):
        on[:, SHAPES:] = (M["B"][SHAPES:] ** 2).sum(1).T > 0.5
    P = [M["B"].transpose(1, 2, 0).reshape(n, -1)[:, on.ravel()]] if len(cs) else []
    if nq:
        P.append(
            _pair_block(L, M["at"][pk[:, 0]], M["at"][pk[:, 1]], M["w"], M["sw"], M["center"])
            .transpose(1, 2, 0)
            .reshape(n, -1)
        )
    P = np.asfortranarray(np.hstack(P)) if P else np.zeros((n, 0), F, order="F")
    X = _cross(A, P)
    G = np.block([[M["G"], X], [X.T, _cross(P, P)]]).astype(F)
    own = on.sum(1)
    q0 = p + own.sum()
    start = np.concatenate(
        [np.arange(p), p + np.cumsum(own) - own, q0 + 4 + (kp + 4) * np.arange(nq), q0 + (kp + 4) * np.arange(nq)]
    ).astype(np.int64)
    size = np.concatenate([np.ones(p), own, np.full(nq, kp), np.full(nq, kp + 4)]).astype(np.int64)
    kind = np.repeat(np.arange(4), [p, len(cs), nq, nq]).astype(np.int64)
    own = np.array([0, 1, 2, 3] + [4 + 3 * a + b for a in range(len(L)) for b in range(len(L))])
    decay, rho = (
        np.concatenate([np.ones(p), np.tile(c, len(cs))[on.ravel()], np.tile(q[own], nq)]).astype(F)
        for c, q in ((CURVE_SIZE, PAIR_SIZE), (CURVE_ON, PAIR_ON))
    )
    rho[G.diagonal() < 0.5] = 0
    b = np.arange(len(L))  # terms that share an on/off chance: mirrored products count as one
    prod = (np.minimum.outer(b, b) * len(L) + np.maximum.outer(b, b)).ravel()
    curve = np.r_[1 + np.arange(SHAPES), SHAPES + 3 + FUNCS**2 + np.arange(FINE)]
    term = np.concatenate(
        [
            np.zeros(p),
            np.tile(curve, len(cs))[on.ravel()],
            np.tile(1 + SHAPES + np.r_[0, 0, 1, 1, 2 + prod], nq),
        ]
    ).astype(np.int64)
    live, v = M["live"], M["votes"]
    nr = float((1 / (C[np.ix_(live, live)] ** 8).sum(1)).sum())  # effective number of distinct columns
    lognum = np.log(np.array([live.sum(), live.sum(), max(nr * nr / 2, nq), max(nr * nr / 2, nq), 2]))
    two = v[pk[:, 0]] * v[pk[:, 1]]
    alive = np.concatenate([M["G"].diagonal() > 0.5, np.ones(len(cs) + 2 * nq, bool)])
    return dict(
        P=P,
        cs=cs,
        pk=pk,
        vote=np.concatenate([v, v[cs], two, two]),
        G=_blur(G),
        start=start,
        size=size,
        kind=kind,
        first=np.concatenate([np.arange(p), cs, pk[:, 0], pk[:, 0]]).astype(np.int64),  # the columns of each effect
        second=np.concatenate([np.full(p + len(cs), -1), pk[:, 1], pk[:, 1]]).astype(np.int64),
        decay=decay,
        rho=rho,
        term=term,
        alive=alive,
        lognum=lognum,
    )


def _sample(M, D, y, sweeps, seeds):
    """Draw models over the dictionary, once per seed: size and chance by column (line, curve), pair and difference."""
    A, P, p, cs, nq = M["A"], D["P"], M["p"], D["cs"], len(D["pk"])
    z0, yy, labels = np.concatenate([_cross(A, y), _cross(P, y)]), y @ y, M["labels"]
    if labels:
        labels = labels[0], P, *labels[2:]

    def one(seed):
        o = _draw(D["G"], z0, yy, M["neff"], D, M["V"], sweeps, seed, labels)
        imp, pip, coef, cimp, cpip, role, alone = o
        out = dict(coef=coef, role=role, alone=alone)
        for name, v, c in (("size", imp, cimp), ("prob", pip, cpip)):
            curve = np.zeros(p)
            curve[cs] = v[p : p + len(cs)]
            out[name] = v[:p], curve, v[p + len(cs) :].reshape(2, nq).sum(0), c
        return out

    with ThreadPoolExecutor(min(len(seeds), numba.config.NUMBA_NUM_THREADS)) as pool:  # each repeat has its own numbers
        return list(pool.map(one, seeds))


def _tame(r):
    """Residuals with outlying noise pulled in. The rule (none, clip, or fade out) is the one with the smallest variance
    of an estimate made from noise like r: mean(psi^2) / mean(psi')^2. Normal noise is left alone."""
    r = r - np.median(r)
    sd = 1.4826 * np.median(np.abs(r))
    if not sd > 0:
        return r
    best, out = np.mean(r * r), r
    u = r / sd
    tries = [(np.clip(u, -c, c), np.abs(u) < c) for c in (1.2, 1.5, 2.0, 2.5, 3.0)]
    tries += [(u / (1 + u * u / v), (1 - u * u / v) / (1 + u * u / v) ** 2) for v in FADE]
    for psi, slope in tries:
        k = np.mean(slope)
        if k > 0.2:
            v = 1.02 * np.mean(psi * psi) * (sd / k) ** 2
            if v < best:
                best, out = v, psi * sd / k
    return out


def _strong(M, D, sizes, left):
    """Columns with an effect so strong that the little a shape or a pair may miss of it would be seen."""
    line, curve, pair, diff = sizes
    size = line + curve
    for q, v in ((D["pk"], pair), (np.column_stack([M["V"]["i"], M["V"]["j"]]), diff)):
        np.add.at(size, q[:, 0], v)
        np.add.at(size, q[:, 1], v)
    return M["neff"] * size > STRONG * (left @ left)


def _variances(r, w):
    """The noise variance of every row, 1 on average (by weight), given what a first fit leaves over: a part that all
    rows have plus a part that falls with the weight. Weights can say how precise a row is, or only how much it should
    count; the data tell."""
    v = w / w.mean()
    r = np.abs(r - np.median(r))
    tries = [a + 1 / v for a in np.r_[0, np.logspace(-3, 3, 37)]]
    fits = [-0.5 * np.log(t).mean() - np.log(np.mean(r / np.sqrt(t)) + 1e-300) for t in tries]  # heavy tails are no surprise
    best = tries[int(np.argmax(fits))]
    return best / (w @ best)


def _missed(M, D, coef, y):
    """What the strong columns explain beyond their shapes and pairs, by boosted trees judged on rows held out. Given
    many rows, look-alike columns would otherwise be taken in to mend the shapes of strong effects."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    p, pk, strong, n = M["p"], D["pk"], M["strong"], M["n"]
    if not strong.any():
        return 0
    unit = np.concatenate([strong, strong[D["cs"]], np.zeros(len(pk), bool), strong[pk[:, 0]] & strong[pk[:, 1]]])
    use = np.zeros(len(coef), bool)
    for q in np.flatnonzero(unit):
        use[D["start"][q] : D["start"][q] + D["size"][q]] = True
    coef = coef * use
    left = y - M["A"] @ coef[:p].astype(F) - D["P"] @ coef[p:].astype(F)
    X = M["Z"].copy()
    X[:, M["far"]] += M["tail"]
    X, w, r = X[:, strong], M["w"] * n, left / M["sw"]
    fold = np.arange(n) * min(50, n) // n % 5  # blocks of rows, or whole entities
    if M["groups"] is not None and len(np.unique(M["groups"])) >= 5:
        fold = np.unique(M["groups"], return_inverse=True)[1] % 5
    guess = np.zeros(n, F)
    with threadpool_limits(limits=1):  # sums over threads would differ in the last digit
        for k in np.unique(fold):
            trees = HistGradientBoostingRegressor(
                min_samples_leaf=max(20, n // 1000), early_stopping=False, random_state=0
            )
            trees.fit(X[fold != k], r[fold != k], sample_weight=w[fold != k])
            guess[fold == k] = trees.predict(X[fold == k])
    guess = M["center"](guess) * M["sw"]
    return (np.clip((guess @ left) / max(guess @ guess, 1e-12), 0, 1) * guess).astype(F)


def _finish(M, seed):
    """Look for curves and pairs in what is left and sample; then average longer runs over the last dictionary."""
    y, V, target, fitted, o = M["y"], M["V"], M["target"], M["fitted"], None
    # A separating pilot can leave almost no curvature on the very rows that identified its signal.
    # Update from the posterior mean if either the pilot or a later search has found an effect.
    supported = M["line"].max() > 0.5
    for look in range(LOOKS):
        D = _dictionary(M, *_shortlist(M, y - fitted, o))
        o = _sample(M, D, y, 60, [seed + 20 + look])[0] | dict(cs=D["cs"], pk=D["pk"])
        fitted = M["A"] @ o["coef"][: M["p"]].astype(F) + D["P"] @ o["coef"][M["p"] :].astype(F)
        M["strong"] = _strong(M, D, o["size"], y - fitted)
        if target.many:
            y = (target.given(fitted / M["sw"] * M["scale"], M["center"]) / M["scale"] * M["sw"]).astype(F)
        elif supported or o["role"].max() > 0.5:
            supported = True
            f = target.intercept(M["center"].undo(fitted / M["sw"] * M["scale"]))
            y, fitted = [(M["center"](v) / M["scale"] * M["sw"]).astype(F) for v in (target.response(f), f)]
    runs = _sample(M, D, y - _missed(M, D, o["coef"], y), SWEEPS, [seed + 1000 * k for k in range(CHAINS)])
    o = {k: [np.mean([r[k][q] for r in runs], axis=0) for q in range(4)] for k in ("size", "prob")}
    role, alone = (np.mean([r[k] for r in runs], axis=0) for k in ("role", "alone"))
    big = np.argsort(-o["size"][3])[:600]
    pk = np.concatenate([D["pk"], np.column_stack([V["i"], V["j"]])[big]])
    rank = _coverage(M["C"], o["size"][0] + o["size"][1], pk, np.concatenate([o["size"][2], o["size"][3][big]]), 100)
    rest = np.argsort(-role, kind="stable")
    rank = np.concatenate([rank, rest[~np.isin(rest, rank)]])
    return dict(
        rank=[int(j) for j in rank],
        selected=[int(j) for j in rank if role[j] > 0.5],
        role=role,
        alone=alone,
        pairs=D["pk"],
        pair=o["prob"][2],
        close=np.column_stack([V["i"], V["j"]]),
        diff=o["prob"][3],
    )


def _outcomes(X, y, w, groups, time):
    """One row per entity (or time) if the target has a single value there: its rows are then one outcome, not many."""
    labels = [groups, time]
    for k in (0, 1):
        if labels[k] is None:
            continue
        rows = w > 0
        X, y, w, labels = X[rows], y[rows], w[rows], [g if g is None else g[rows] for g in labels]
        level, at, u = np.unique(labels[k], return_index=True, return_inverse=True)
        if len(level) == len(y) or len(level) < 2 or (y != y[at][u]).any():
            continue
        S, ok = sp.csr_matrix((w, (u, np.arange(len(u))))), np.isfinite(X)
        with np.errstate(invalid="ignore"):
            X = (S @ np.where(ok, X, 0).astype(np.float64) / (S @ ok.astype(np.float64))).astype(F)
        same = [g is not None and (g == g[at][u]).all() for g in labels]
        labels = [g[at] if s else None for g, s in zip(labels, same)]
        if k == 0:
            labels[0] = None
        y, w = y[at], np.bincount(u, w) / np.bincount(u)
    return X, y, w, *labels


def search(X, y, w, groups, time, seed):
    """Ranking, selected columns, and the chance of a role, and of a line or curve, for every column; the chance of
    every shortlisted pair, and of every difference of two correlated columns. y and w are finite, X may have missing
    values, groups and time are integer codes or None."""
    return _finish(_build(*_outcomes(X, y, w, groups, time), seed), seed)
