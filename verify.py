#!/usr/bin/env python3
"""Hitchin's conjecture in exceptional types and classical congruences.

Exact finite certificates, using only the Python standard library.
All Lie matrices are stored as lists of sparse columns (row, value).
The classical band matrices only store the coefficient in each column.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache, reduce
from itertools import combinations, permutations
from math import comb, factorial, gcd
from time import monotonic

if not __debug__:
    raise RuntimeError("Assertions must be enabled")


# Classical bands and the signed subset recurrence


def mats(n, k):
    f = [j * (n - j) for j in range(n + 1)]
    U = [[int(j >= k) for j in range(n)]]
    for i in range(1, 2 * k + 1):
        a = U[-1] + [0]
        b = []
        for j in range(n):
            t = j + i - k
            if 0 <= t < n:
                r = f[t] * a[j] - f[j + 1] * a[j + 1]
                assert r % i == 0
                b.append(r // i)
            else:
                b.append(0)
        U.append(b)
    return U


def scalar(n, k):
    U = mats(n, k)
    return band_alt(U[: 2 * k], k, k)


def band_alt(U, k, start):
    """Apply the standard polynomial to one column, reversing the final word sign."""
    n = len(U[0])
    data = {0: (start, 1)}
    for step in range(2 * k):
        out = {}
        for mask, (j, a) in data.items():
            if not a:
                continue
            for i in range(max(0, k - j), min(2 * k, n + k - j)):
                if (mask >> i) & 1 or not U[i][j]:
                    continue
                new = mask | (1 << i)
                t = j + i - k
                sign = pow(-1, bin(mask >> i).count("1"))
                out[new] = (t, out.get(new, (0, 0))[1] + sign * a * U[i][j])
        data = out
    return pow(-1, k) * data.get((1 << (2 * k)) - 1, (0, 0))[1]


# Sparse linear algebra and integral root models


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


def intvec(v):
    d = 1
    for n in v:
        d = d * n.denominator // gcd(d, n.denominator)
    w = [int(t * d) for t in v]
    g = reduce(gcd, w, 0)
    assert g > 0
    return [t // g for t in w]


def solve(A, rhs=None):
    n = len(A[0])
    if rhs is None:
        rhs = [0] * len(A)
    M = [[Fraction(a) for a in row + [r]] for row, r in zip(A, rhs)]
    piv = []
    for j in range(n):
        r = len(piv)
        t = next((i for i in range(r, len(M)) if M[i][j]), None)
        if t is None:
            continue
        M[t], M[r] = M[r], M[t]
        M[r] = [v / M[r][j] for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][j]:
                M[i] = [a - M[i][j] * b for a, b in zip(M[i], M[r])]
        piv.append(j)
    x = [0] * n
    if len(piv) < n:
        assert len(piv) == n - 1
        x[next(j for j in range(n) if j not in piv)] = 1
    for i, j in enumerate(piv):
        x[j] = M[i][-1] - sum(a * b for a, b in zip(M[i], x))
    assert all(sum(a * b for a, b in zip(row, x)) == y for row, y in zip(A, rhs))
    return x


def action(A, w):
    z = defaultdict(int)
    for i, a in w.items():
        for j, b in A[i]:
            z[j] += a * b
    return {i: v for i, v in z.items() if v}


def lincomb(terms, n):
    res = [defaultdict(int) for _ in range(n)]
    for a, M in terms:
        for i, ar in enumerate(M):
            for j, b in ar:
                res[i][j] += a * b
    return [[(j, b) for j, b in c.items() if b] for c in res]


def diag(v):
    return [[(j, b)] if b else [] for j, b in enumerate(v)]


def prod(A, B):
    R = []
    for col in B:
        z = defaultdict(int)
        for i, a in col:
            for j, b in A[i]:
                z[j] += a * b
        R.append(sorted((j, b) for j, b in z.items() if b))
    return R


def bracket(A, B):
    return lincomb([(1, prod(A, B)), (-1, prod(B, A))], len(A))


def tr(A):
    return sum(b for i, col in enumerate(A) for j, b in col if i == j)


def reduce_mat(A, p):
    return [sorted((j, b % p) for j, b in col if b % p) for col in A]


def scale_mat(A, c):
    return [[(j, c * b) for j, b in col if c * b] for col in A]


class RootModel:
    """Simply laced root data with signed brackets and integral matrices."""

    def __init__(self, r):
        self.r = r
        edges = [(i + 1, i) for i in range(r - 2)] + [(r - 1, 2 if r > 4 else 1)]
        C = self.C = [
            [2 * int(i == j) - int((max(i, j), min(i, j)) in edges) for j in range(r)]
            for i in range(r)
        ]
        self.c = [int(t) for t in solve(C, [2] * r)]
        self.simp = [tuple(int(i == j) for j in range(r)) for i in range(r)]
        pos = set(self.simp)
        new = pos
        while new:
            new = {
                add(a, b) for a in new for j, b in enumerate(self.simp) if self.wt(a)[j] == -1
            } - pos
            pos |= new
        self.pos = sorted(pos, key=lambda x: (sum(x), x))
        self.roots = [neg(a) for a in reversed(self.pos)] + self.pos
        self.idx = {a: r + i for i, a in enumerate(self.roots)}
        self.N = r + len(self.roots)
        self.grades = [0] * r + list(map(sum, self.roots))
        self.by = defaultdict(list)
        for i, j in enumerate(self.grades):
            self.by[j].append(i)
        self.exp = [
            i
            for i in range(1, max(self.grades) + 1)
            for _ in range(len(self.by[i]) - len(self.by[i + 1]))
        ]
        self.E = [self.ad(a, edges) for a in self.simp]
        self.F = [scale_mat(self.ad(neg(a), edges), -1) for a in self.simp]
        self.e = lincomb([(1, A) for A in self.E], self.N)
        self.f = lincomb(zip(self.c, self.F), self.N)

    def wt(self, a):
        return tuple(sum(i * j for i, j in zip(a, c)) for c in self.C)

    def ad(self, a, edges):
        w = self.wt(a)
        res = [[(self.idx[a], -v)] if v else [] for v in w]
        for b in self.roots:
            if b == neg(a):
                res.append([(i, -v) for i, v in enumerate(a) if v])
            elif add(a, b) in self.idx:
                v = pow(
                    -1,
                    (sum(i * j for i, j in zip(a, b)) + sum(a[i] * b[j] for i, j in edges)) % 2,
                )
                res.append([(self.idx[add(a, b)], v)])
            else:
                res.append([])
        return res

    def highest(self, m):
        I = self.by[m]
        A = [[dict(self.e[i]).get(j, 0) for i in I] for j in self.by[m + 1]]
        v = intvec(solve(A)) if A else [1]
        return {i: a for i, a in zip(I, v) if a}

    def configure(self, small=False):
        if small:
            l = [self.simp[self.r - 2]]
            for w in l:
                for i, b in enumerate(w):
                    if b == 1:
                        v = add(w, neg(self.C[i]))
                        if v not in l:
                            l.append(v)
            E = [
                [[(l.index(add(w, self.C[i])), 1)] if w[i] == -1 else [] for w in l]
                for i in range(self.r)
            ]
            F = [
                [[(l.index(add(w, neg(self.C[i]))), 1)] if w[i] == 1 else [] for w in l]
                for i in range(self.r)
            ]
            self.ht = [sum(j * k for j, k in zip(w, self.c)) for w in l]
        else:
            E, F = self.E, self.F
            self.ht = [2 * b for b in self.grades]
        self.gen = (E, F)
        n = self.n = len(E[0])
        self.R = {self.idx[a]: A for a, A in zip(self.simp, E)}
        self.R.update({self.idx[neg(a)]: scale_mat(A, -1) for a, A in zip(self.simp, F)})
        self.R.update({i: bracket(A, B) for i, (A, B) in enumerate(zip(E, F))})
        for b in self.pos[self.r :]:
            for s, gen in [(1, E), (-1, F)]:
                a = b if s == 1 else neg(b)
                for i, t in enumerate(self.simp):
                    u = add(a, neg(t) if s == 1 else t)
                    if u in self.idx:
                        j = self.idx[u]
                        sign = dict((self.E if s == 1 else self.F)[i][j])[self.idx[a]]
                        self.R[self.idx[a]] = scale_mat(bracket(gen[i], self.R[j]), sign)
                        break
        self.Y = lincomb(zip(self.c, F), n)
        self.X = lincomb([(1, A) for A in E], n)

    def module(self, m):
        w = self.highest(m)
        B = []
        for i in range(2 * m + 1):
            B.append(lincomb(((c, self.R[j]) for j, c in w.items()), self.n))
            w = action(self.f, w)
            if w:
                g = reduce(gcd, w.values(), 0)
                assert g > 0
                w = {j: b // g for j, b in w.items()}
        assert not w
        return B


# Batched classical and weight-graded alternating products


def packed(k, q, L=8):
    """Evaluate the subset recurrence simultaneously for (q+1)/2 <= n <= q.
    The inner recursion solves the triangular system on the L low bits.
    The outer table holds one cardinality layer of the remaining bits.
    All lanes are independent, also when some matrix entries are zero.
    """
    assert (q == 31 and k <= 13) or (q == 37 and k <= 12)
    assert 0 < L <= 2 * k
    # Check the full possible range of each carry-free reduction.
    if q == 31:
        assert 26 * 33 * 30 < 1 << 15
        for x in range(1 << 15):
            a = (x & 31) + ((x >> 5) & 31) + (x >> 10)
            v = (a & 31) + (a >> 5)
            assert v <= 33 and (v - x) % 31 == 0
    else:
        assert 24 * 100 * 36 < 1 << 17
        for x in range(1 << 17):
            t = (x >> 5) * 7084
            assert t < 1 << 25 and 0 <= x - (t >> 13) * 37 <= 100
    ns = list(range((q + 1) // 2, q + 1))
    W = 15 if q == 31 else 25
    # Group neighboring weights near zero. The selected remaining weights
    # must be taken in increasing order, with their permutation sign.
    order = sorted(range(2 * k), key=lambda i: abs(i - k))[:L]
    order += sorted(set(range(2 * k)) - set(order))
    perm = pow(-1, sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]))
    B = len(ns) * W
    T = [mats(n, k) for n in ns]

    def pack(xs):
        return sum(x << (W * j) for j, x in enumerate(xs))

    def make(i, y, s):
        a = order[i]
        j = y + k - a
        return [
            int(0 <= j < n and 0 <= y < n) * (s * t[a][j] % q) if 0 <= j < n else 0
            for n, t in zip(ns, T)
        ]

    def offs(inds):
        o = [0]
        for i in inds:
            o += [x + order[i] - k for x in o]
        return o

    u = offs(range(L))
    lo, hi = min(u), max(u)

    # Each set bit of a scalar multiplier masks out one copy of its lane.
    @lru_cache(None)
    def masks(i, y, j, sgn):
        if j == 0:
            row = make(i, y, sgn)
            return tuple(pack(((a >> b & 1) * 127 for a in row)) for b in range(q.bit_length()))
        a = masks(i, y, j - 1, sgn)
        b = masks(i, y + order[j - 1] - k, j - 1, -sgn)
        return tuple(c + (d << (B << (j - 1))) for c, d in zip(a, b))

    def table(i, y, s):
        return masks(i, y, min(i, L), s)

    units = [((1 << (B << i)) - 1) // ((1 << W) - 1) for i in range(L + 1)]
    cuts = [(1 << (B << i)) - 1 for i in range(L + 1)]
    if q == 31:
        bs = [(a * 31, a * (31 << 5), a * (31 << 10)) for a in units]

        def rem(x, i):
            a, b, c = bs[i]
            x = (x & a) + ((x & b) >> 5) + ((x & c) >> 10)
            x = (x & a) + ((x & b) >> 5)
            return x

        def times(x, t):
            a, b, c, d, e = t
            return (x & a) + ((x & b) << 1) + ((x & c) << 2) + ((x & d) << 3) + ((x & e) << 4)

    else:
        bs = [(a * ((1 << 17) - 32), a * ((1 << 25) - (1 << 13))) for a in units]

        def rem(x, i):
            a, b = bs[i]
            return x - (((((x & a) >> 5) * 7084) & b) >> 13) * 37

        def times(x, t):
            a, b, c, d, e, f = t
            return (
                (x & a)
                + ((x & b) << 1)
                + ((x & c) << 2)
                + ((x & d) << 3)
                + ((x & e) << 4)
                + ((x & f) << 5)
            )

    def inner(x, i, y):
        if not x:
            return 0
        if i == 0:
            return rem(x, 0)
        i -= 1
        a = inner(x & cuts[i], i, y)
        v = y + order[i] - k
        z = x >> (B << i)
        if a:
            z += times(a, table(i, v, 1))
        return a + (inner(z, i, v) << (B << i))

    U = offs(range(L, 2 * k))
    data = {0: inner(units[0], L, k)}
    # Process high masks one cardinality at a time.
    for r in range(1, 2 * k - L + 1):
        ans = {}
        h = (1 << r) - 1
        while h < len(U):
            y = k + U[h]
            if y + hi >= 0 and y + lo < q:
                a = h
                z = 0
                s = 1
                while a:
                    bit = a & -a
                    x = data.get(h - bit, 0)
                    if x:
                        z += times(x, table(bit.bit_length() - 1 + L, y, s))
                    s = -s
                    a -= bit
                if z:
                    ans[h] = inner(z, L, y)
            l = h & -h
            v = h + l
            h = v | (((h ^ v) >> 2) // l)
        data = ans
    a = data[len(U) - 1] >> (B * ((1 << L) - 1))
    masks.cache_clear()
    return [perm * ((a >> (W * j)) & ((1 << W) - 1)) % q for j in range(len(ns))]


def height_trace(B, grades, q):
    # One representative per cyclic class, pinning the first slot.
    # Input states of each fixed grade are packed together.
    m = (len(B) - 1) // 2
    n = len(grades)
    lanes = Counter()
    lane = []
    for s in grades:
        lane.append(lanes[s])
        lanes[s] += 1
    h = max(lanes.values())
    width = (factorial(2 * m) * pow(h * q, 2 * m + 1)).bit_length() + 1
    v = [0] * n
    for i, col in enumerate(B[0]):
        for j, b in col:
            assert grades[j] - grades[i] == 2 * m
            v[j] += (b % q) << (width * lane[i])
    R = []
    for l, A in enumerate(B[1:], 1):
        P = []
        N = []
        for i, col in enumerate(A):
            for j, b in col:
                assert grades[j] - grades[i] == 2 * (m - l)
                if b % q:
                    P.append((i, j, b % q))
                    N.append((i, j, -b % q))
        R.append((P, N))
    data = {0: v}
    for r in range(2 * m):
        out = {}
        for mask, a in data.items():
            z = ((1 << (2 * m)) - 1) ^ mask
            sign = 0
            while z:
                l = z & -z
                b = l.bit_length() - 1
                z -= l
                T = out.get(mask + l)
                if T is None:
                    T = out[mask + l] = [0] * n
                for i, j, u in R[b][(b + sign) & 1]:
                    if a[i]:
                        T[j] += a[i] * u
                sign += 1
        data = out
    x = data[(1 << (2 * m)) - 1]
    return sum((y >> (width * lane[i])) & ((1 << width) - 1) for i, y in enumerate(x)) % q


# Representation relations, diagram automorphisms and cyclic tests


def same(A, B):
    assert len(A) == len(B) and all(sorted(a) == sorted(b) for a, b in zip(A, B))


def serre(E, F, C):
    r = len(C)
    H = [bracket(e, f) for e, f in zip(E, F)]
    zeros = [[] for _ in E[0]]
    for i, j in [(i, j) for i in range(r) for j in range(r)]:
        same(bracket(H[i], H[j]), zeros)
        same(bracket(E[i], F[j]), H[i] if i == j else zeros)
        for S, sign in [(E, 1), (F, -1)]:
            same(bracket(H[i], S[j]), scale_mat(S[j], sign * C[i][j]))
            if i != j:
                a = S[j]
                for _ in range(1 - C[i][j]):
                    a = bracket(S[i], a)
                same(a, zeros)
    return H


def check_rep(g):
    # Check all simple generator actions, including their signs on nonsimple roots.
    H = serre(*g.gen, g.C)
    same(lincomb(zip(g.c, H), g.n), diag(g.ht))
    same(bracket(g.X, g.Y), diag(g.ht))
    assert len(g.R) == g.N
    for family, images in zip((g.E, g.F), g.gen):
        for op, Y in zip(family, images):
            for i, col in enumerate(op):
                expected = lincomb(((a, g.R[j]) for j, a in col), g.n)
                same(bracket(Y, g.R[i]), expected)
    # Distinct strings of the dimensions recorded here exhaust the adjoint.
    assert sum(2 * m + 1 for m in g.exp) == g.N
    for m in sorted(set(g.exp)):
        if g.exp.count(m) > 1:
            continue
        B = g.module(m)
        assert not any(bracket(g.X, B[0]))
        assert not any(bracket(g.Y, B[-1]))
        cur = B[0]
        for i, b in enumerate(B):
            assert any(b)
            assert all(
                g.ht[j] - g.ht[l] == 2 * (m - i) for l, col in enumerate(b) for j, t in col
            )
            if i:
                z = bracket(g.Y, cur)
                same(bracket(g.X, z), scale_mat(cur, i * (2 * m + 1 - i)))
                a = next(v for col in z for j, v in sorted(col))
                c = next(v for col in b for j, v in sorted(col))
                same(scale_mat(z, c), scale_mat(b, a))
            cur = b


def folding(g):
    # Pinned diagram automorphism as a signed permutation matrix.
    perm, outer, order, exps = (
        ([2, 1, 3, 0], [[0, 2, 3], [1]], 3, [1, 5])
        if g.r == 4
        else ([4, 3, 2, 1, 0, 5], [[0, 4], [1, 3], [2], [5]], 2, [1, 5, 7, 11])
    )
    sigma = [[(j, 1)] for j in perm] + [None] * len(g.roots)
    for i, j in enumerate(perm):
        for sign in (1, -1):
            sigma[g.idx[tuple(sign * t for t in g.simp[i])]] = [
                (g.idx[tuple(sign * t for t in g.simp[j])], 1)
            ]
    for b in g.pos[g.r :]:
        for s, A in [(1, g.E), (-1, g.F)]:
            a = tuple(s * t for t in b)
            for i, t in enumerate(g.simp):
                u = add(a, tuple(-s * v for v in t))
                if u in g.idx:
                    j = g.idx[u]
                    c = dict(A[i][j])[g.idx[a]]
                    z = action(A[perm[i]], dict(sigma[j]))
                    sigma[g.idx[a]] = [(t, c * b0) for t, b0 in z.items()]
                    break
    for gen in (g.E, g.F):
        for i, j in enumerate(perm):
            same(prod(sigma, gen[i]), prod(gen[j], sigma))
    proj = diag([1] * g.N)
    power = proj
    for _ in range(order - 1):
        power = prod(sigma, power)
        proj = lincomb([(1, proj), (1, power)], g.N)
    same(prod(sigma, power), diag([1] * g.N))
    for b, I in g.by.items():
        assert sum(dict(proj[i]).get(i, 0) for i in I) == order * sum(abs(b) <= m for m in exps)
    for m in exps:
        w = g.highest(m)
        assert action(sigma, w) == w
    C = [[sum(g.C[i][J[0]] for i in I) for J in outer] for I in outer]
    gens = [[lincomb(((1, U[i]) for i in I), g.N) for I in outer] for U in [g.E, g.F]]
    serre(*gens, C)
    assert C == (
        [[2, -3], [-1, 2]]
        if g.r == 4
        else [[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]]
    )
    assert all(len({g.c[i] for i in I}) == 1 for I in outer)


def vander(p):
    a = 1
    for i in range(p):
        for j in range(i):
            a = a * (i - j) % p
    k = (p - 1) // 2
    assert a == pow(-1, k * (k + 1) // 2) * factorial(k) % p
    for i in range(1, p):
        x = [i * j % p for j in range(p)]
        assert pow(-1, sum(v > u for j, v in enumerate(x) for u in x[j + 1 :])) % p == pow(
            i, k, p
        )
    return a


PRIMES = {
    4: {5: (10, 1)},
    6: {5: (4, 7), 8: (6, 10), 11: (18, 5)},
    7: {5: (7, 4), 9: (6, 13), 11: (13, 10)},
    8: {11: (7, 16), 23: (38, 38), 29: (22, 22)},
}
COMPOSITE = {4: {}, 6: {4: 60, 7: 3}, 7: {7: 81}, 8: {7: 58}}


def translation_obstruction(g, m, p):
    # Conjugation in the primitive integral basis. For D_j=product
    # of lowering divisors, its entry (j,i) is D_j / (D_i (j-i)!).
    w = g.highest(m)
    D = [1]
    for i in range(1, 2 * m + 1):
        w = action(g.f, w)
        h = reduce(gcd, w.values(), 0)
        assert h > 0 and (h * D[-1]) % factorial(i) == 0
        D.append(h * D[-1])
        w = {j: v // h for j, v in w.items()}
    d = len(D)
    U = []
    for i in range(d):
        col = []
        for j in range(i + 1, d):
            c, t = divmod(D[j], D[i] * factorial(j - i))
            assert t == 0
            if c % p:
                col.append((j, c % p))
        U.append(col)
    if p == 29:
        assert m == 17
        cur = diag([1] * d)
        for j in range(p - 1):
            cur = reduce_mat(prod(U, cur), p)
        assert any(cur) and not any(reduce_mat(prod(U, cur), p))
        return
    k, t = divmod(d, p)
    assert t == 0 and k > 1 and k % 2 == 1
    assert all({j for j, v in U[i]} == set(range(i + 1, p * (i // p + 1))) for i in range(d))
    assert (D[p] // factorial(p)) % p == 0
    assert sum(m - i * p for i in range(k)) == k * (p - 1) // 2
    assert (k + 1) * (p - 1) // 2 < k * (p - 1)
    vander(p)


def exceptional(witness):
    """Build the Lie models, compute cyclic traces and verify branching."""
    models = {}
    for_fold = {4: "G2", 6: "F4"}
    for_type = {4: "D4", 6: "E6", 7: "E7", 8: "E8"}
    cubic = {4: 672, 6: 1872, 7: 9576, 8: 148800}
    for r, D, n, exps in [
        (4, 28, 28, [1, 3, 3, 5]),
        (6, 78, 27, [1, 4, 5, 7, 8, 11]),
        (7, 133, 56, [1, 5, 7, 9, 11, 13, 17]),
        (8, 248, 248, [1, 7, 11, 13, 17, 19, 23, 29]),
    ]:
        g = RootModel(r)
        assert g.N == D and g.exp == exps
        assert max(g.grades) == exps[-1]
        assert all(sum(i * j for i, j in zip(g.c, row)) == 2 for row in g.C)
        assert all(sum(c * d for c, d in zip(a, g.wt(a))) == 2 for a in g.roots)
        H = serre(g.E, g.F, g.C)
        same(lincomb(zip(g.c, H), D), diag([2 * a for a in g.grades]))
        same(bracket(g.e, g.f), diag([2 * a for a in g.grades]))
        if r in (4, 6):
            folding(g)
        g.configure(r in (6, 7))
        assert g.n == n
        check_rep(g)
        models[r] = g
        val = tr(prod(bracket(g.X, g.Y), diag(g.ht)))
        assert val == cubic[r] > 0
        if r != 4:
            witness[for_type[r], 3] = (val, 0)
        if r in for_fold:
            witness[for_fold[r], 3] = (val, 0)
        powers = [diag([1] * n)]
        for a in range(1, max(g.ht) + 1):
            Z = prod(g.Y, powers[-1])
            assert all(v % a == 0 for col in Z for i, v in col)
            powers.append([[(i, v // a) for i, v in col] for col in Z])
        assert not any(prod(g.Y, powers[-1]))
        for m in sorted(set(g.exp) & {4, 7, 13, 17, 19}):
            for p in (3, 5, 7, 13, 29):
                if (2 * m + 1) % p == 0 or (p == 29 and m == 17):
                    translation_obstruction(g, m, p)
        for k, (t, res) in PRIMES[r].items():
            p = 2 * k + 1
            assert all(p % i for i in range(2, p))
            x = g.module(k)[0]
            T = tr(prod(x, powers[k]))
            assert T % p == t and t != 0
            computed = -T * pow(vander(p), -1, p) % p
            assert computed == res != 0
            if r != 4:
                witness[for_type[r], p] = (computed, p)
            if r == 4 or (r == 6 and p in (11, 23)):
                witness[for_fold[r], p] = (computed, p)
            # The polynomial exp(tY) X exp(-tY) has degree 2k.
            # Test its coefficients by an independent iterated bracket.
            V = x
            orbit = [V]
            for i in range(1, 2 * k + 1):
                Z = bracket(g.Y, V)
                assert all(b % i == 0 for col in Z for j, b in col)
                V = [[(j, b // i) for j, b in col] for col in Z]
                assert any(V)
                orbit.append(V)
            assert not any(bracket(g.Y, V))
            if p == 11:
                assert height_trace(orbit, g.ht, p) == res
        for m, res in COMPOSITE[r].items():
            assert height_trace(g.module(m), g.ht, 101) == res != 0
        print(
            "D4/G2" if r == 4 else ("E6/F4" if r == 6 else "E" + str(r)),
            "cyclic certificates verified",
            flush=True,
        )
    adjoint = RootModel(7)
    adjoint.configure()
    check_rep(adjoint)
    models[0] = adjoint
    g, h = models[7], models[8]
    restricted = Counter(weights(h, [0, 1, 2, 3, 4, 5, 7]))
    assert restricted == (
        Counter(weights(adjoint, range(7)))
        + Counter(weights(g, range(7)) * 2)
        + Counter({(0,) * 7: 3})
    )
    compare_divided_strings(g, h)
    return models


# Determinant moments, dimension polynomials and all-rank tests


def prodints(L):
    z = 1
    for a in L:
        z *= a
    return z


def resultant_moment(k):
    # Maximal minors of the k by 2k shift matrix with a generic row.
    # In the first (reversed) block the signs cancel the Laplace signs.
    # Base k+1 encodes the exponent vector of each monomial.
    states = {0: {0: 1}}
    for r in range(k):
        new = {}
        for mask, poly in states.items():
            for j in range(k + 1):
                t = j + r
                if mask >> t & 1:
                    continue
                a = new.setdefault(mask | 1 << t, defaultdict(int))
                s = pow(-1, bin(mask >> t).count("1"))
                delta = pow(k + 1, j)
                for l, c in poly.items():
                    a[l + delta] += s * c
        states = new

    @lru_cache(None)
    def moment(l):
        v = 1
        for j in range(k + 1):
            l, b = divmod(l, k + 1)
            v *= factorial(b) * pow(comb(k, j), b)
        return v

    ans = 0
    for mask, A in states.items():
        rev = int(format(mask, "0%db" % (2 * k))[::-1], 2)
        B = states[(1 << (2 * k)) - 1 - rev]
        ans += sum(x * B.get(t, 0) * moment(t) for t, x in A.items())
    return ans


def coeffs(k, d):
    # Interpolate P_k(n^2) in the ordinary power basis by Newton differences.
    ans = [0] * (d + 1)
    factor = [1]
    for n in range(k + 1, k + d + 3):
        a = n * n
        v = scalar(n, k)
        num = v - sum(t * pow(a, j) for j, t in enumerate(ans))
        if len(factor) > len(ans):
            assert num == 0
            break
        den = sum(t * pow(a, j) for j, t in enumerate(factor))
        b, r = divmod(num, den)
        assert r == 0
        for j, t in enumerate(factor):
            ans[j] += b * t
        factor = [v - a * u for u, v in zip(factor + [0], [0] + factor)]
    assert ans[-1] != 0
    return ans


def sl_matrices(n, k):
    U = mats(n, k)
    return [[[(j + i - k, v)] if v else [] for j, v in enumerate(a)] for i, a in enumerate(U)]


def classical_strings(n):
    E = [[(j - 1, 1)] if j else [] for j in range(n)]
    F = [[(j + 1, (j + 1) * (n - j - 1))] if j < n - 1 else [] for j in range(n)]
    H = diag([n - 1 - 2 * j for j in range(n)])
    same(bracket(E, F), H)
    same(bracket(H, E), scale_mat(E, 2))
    same(bracket(H, F), scale_mat(F, -2))
    assert sum(2 * k + 1 for k in range(1, n)) == n * n - 1
    assert sum(2 * k + 1 for k in range(1, n, 2)) == n * (n + pow(-1, n)) // 2
    O = [[(n - 1 - j, pow(-1, j))] for j in range(n)]
    for k in range(1, n):
        U = sl_matrices(n, k)
        nil = [[] for _ in range(n)]
        for i, X in enumerate(U):
            assert any(X) and tr(X) == 0
            same(bracket(F, X), scale_mat(U[i + 1], i + 1) if i < 2 * k else nil)
            same(bracket(E, X), scale_mat(U[i - 1], 2 * k + 1 - i) if i else nil)
            same(bracket(H, X), scale_mat(X, 2 * (k - i)))
            t = [[] for _ in range(n)]
            for j, c in enumerate(X):
                for a, b in c:
                    t[a].append((j, b))
            same(prod(t, O), scale_mat(prod(O, X), pow(-1, k)))
        if n % 2 and n >= 7:
            assert sum(2 * j + 1 for j in range(1, n, 2)) + n == (n + 1) * n // 2
        assert tr(prod(U[0], U[-1])) == pow(-1, k) * pow(factorial(k), 2) * comb(
            n + k, 2 * k + 1
        )


def pfaffian_check():
    for l in (3, 4, 5, 6):
        d = 2 * l - 1

        def biv(i, j):
            a = [[] for _ in range(d + 1)]
            a[i] = [(j, -1)]
            a[j] = [(i, 1)]
            return a

        B = [biv(0, i) for i in range(1, d + 1)]
        for i, j in combinations(range(d), 2):
            same(bracket(B[i], B[j]), scale_mat(biv(i + 1, j + 1), -1))
        if l % 2 == 0:
            # Pin the last edge and separately test the off-diagonal copy.
            for edges, expect in (
                ([biv(i, 1 + i % d) for i in range(1, d + 1)], 2),
                (B, 0),
            ):
                dp = {0: edges[-1]}
                for mask in range(1, (1 << (d - 1))):
                    terms = []
                    bits = mask
                    sign = 1
                    while bits:
                        b = bits & -bits
                        terms.append((sign, prod(edges[b.bit_length() - 1], dp[mask - b])))
                        sign = -sign
                        bits -= b
                    dp[mask] = lincomb(terms, d + 1)
                assert tr(dp[(1 << (d - 1)) - 1]) == expect
        if l <= 4:
            s = 0
            for a in permutations(range(1, d + 1)):
                sign = pow(-1, sum(x > y for i, x in enumerate(a) for y in a[i + 1 :]))
                pairs = [(0, a[0])] + [(a[i + 1], a[i]) for i in range(1, d, 2)]
                b = [x for pair in pairs for x in pair]
                s += sign * pow(-1, sum(x > y for i, x in enumerate(b) for y in b[i + 1 :]))
            assert s == pow(-1, l - 1) * factorial(d)


def shift_check(k):
    # Direct diagonal entry on the descending upper and ascending lower shifts.
    D = list(range(-k, 0)) + list(range(1, k + 1))
    states = {0: (0, 1)}
    for _ in range(2 * k):
        out = {}
        for mask, (j, a) in states.items():
            for i, t in enumerate(D):
                if not 0 <= j + t <= k or mask >> i & 1:
                    continue
                s = pow(-1, bin(mask & ((1 << i) - 1)).count("1"))
                z = mask + (1 << i)
                out[z] = (j + t, out.get(z, (0, 0))[1] + s * a)
        states = out
    assert states[(1 << (2 * k)) - 1] == (0, 1)


def divided_power_check(q, p):
    k = q - 1
    for n in (q, 2 * q, 3 * q):
        for i, row in enumerate(mats(n, k)):
            for j, b in enumerate(row):
                y = j + i - k
                if not 0 <= y < n:
                    continue
                # In the monomial basis the e^k/k! string has these entries.
                a, r = divmod(b * factorial(j), factorial(y) * factorial(k))
                assert r == 0
                assert a % p == (pow(-1, i) * int(j // q == y // q)) % p
        if k <= 7:
            assert (
                Fraction(
                    scalar(n, k), pow(factorial(k), 2 * k - 1) * comb(2 * k, k)
                ).denominator
                % p
            )
            w = Fraction(scalar(n, k), pow(factorial(k), 2 * k - 1) * comb(2 * k, k))
            assert (w.numerator - w.denominator) % p == 0


def character_expansion(m):
    """Independent expansion of the two-dimensional trace polynomial, m=1,2."""
    d = 2 * m + 1
    factors = defaultdict(int)
    slots = range(d)
    for r in range(2, d + 1):
        for I in combinations(slots, r):
            zz = tuple(int(i in I) for i in slots)
            for mask in range(1 << r):
                tt = [0] * d
                for b in range(r):
                    tt[I[(b + 1 - (mask >> b & 1)) % r]] += 1
                factors[zz + tuple(tt)] += pow(-1, bin(mask).count("1"))
    factors = [(a, b) for a, b in factors.items() if b]
    want = (m,) * d
    zero = (0,) * (2 * d)
    cur = {zero: 1}
    H = []
    for j in range(1, m * d // 2 + 1):
        nxt = defaultdict(int)
        for a, b in cur.items():
            for u, v in factors:
                z = tuple(a[i] + u[i] for i in slots)
                if max(z) > m:
                    continue
                t = tuple(a[i + d] + u[i + d] for i in slots)
                if max(t) >= d:
                    continue
                nxt[z + t] += b * v
        cur = {a: b for a, b in nxt.items() if b}
        h = 0
        for perm in permutations(slots):
            sign = pow(-1, sum(x > y for i, x in enumerate(perm) for y in perm[i + 1 :]))
            h += sign * cur.get(want + perm, 0)
        H.append(h)
    for n in range(m + 1, 12):
        lhs = pow(-1, m) * d * comb(n + m, d) * scalar(n, m) // pow(factorial(m), 2 * m - 1)
        rhs = sum(comb(n + j, 2 * j + 1) * h for j, h in enumerate(H, 1))
        assert lhs == rhs
    return H


def small_checks():
    for m in (1, 2):
        assert character_expansion(m) == ([-6] if m == 1 else [0, -60, -12600, 0, 0])
    for n in range(2, 17):
        classical_strings(n)
    pfaffian_check()
    for q, p in [
        (2, 2),
        (3, 3),
        (4, 2),
        (5, 5),
        (7, 7),
        (8, 2),
        (9, 3),
        (16, 2),
        (25, 5),
        (27, 3),
    ]:
        divided_power_check(q, p)
    for k in range(1, 9):
        shift_check(k)
    top = [2, -12, -540, 241920, 510300000, -8505272160000, -977595438646827000]
    for k, D in enumerate([0, 1, 4, 8, 14, 22, 31], 1):
        a = scalar(k + 1, k)
        t = pow(factorial(k), 2 * k - 1)
        R = resultant_moment(k)
        B = prodints(comb(k, j) for j in range(k))
        assert a == t * top[k - 1] == t * pow(-1, k * (k - 1) // 2) * B * R
        assert R > 0
        assert D == (0 if k == 1 else (k * (2 * k + 1) - k * (k + 1) // 2 - 2 * k - 1) // 2)
        poly = coeffs(k, D)
        for i, x in enumerate(poly):
            assert x * pow(-1, i) > 0
            shifted = sum(
                comb(j, i) * poly[j] * pow(k + 1, 2 * (j - i)) for j in range(i, D + 1)
            )
            assert shifted * (pow(-1, i) if i else top[k - 1]) > 0
        if k == 3:
            assert poly == [
                2531227501440,
                -343693173600,
                15290220960,
                -244127520,
                816480,
            ]
        if k in (2, 4, 6):
            stair_polynomial(poly, k)
        assert all(x % p == 0 for p in [2, 3, 5, 7, 11, 13] if k < p <= 2 * k for x in poly)
        for n in (k + 1, k + 2):
            c = scalar(n, k)
            omega = pow(-1, k) * c * pow(factorial(k), 2) * comb(n + k, 2 * k + 1)
            assert c % t == 0
            for p in (101, 103):
                assert (
                    height_trace(sl_matrices(n, k), list(range(n - 1, -n, -2)), p) == omega % p
                )
        if k in (1, 2, 3, 5, 6):
            p = 2 * k + 1
            vander(p)
            assert all(
                scalar(n, k) % p == pow(-1, k * (k + 1) // 2) % p
                for n in range(k + 1, k + 1 + p)
            )
        print("k =", k, "top divided coefficient =", a // t, "degree =", D, flush=True)
    assert scalar(13, 7) > 0 and scalar(12, 7) < 0 and scalar(14, 7) < 0


SMALL = {
    4: (11, [1, 1, 6, 4, 2, 4, 1, 4, 2, 4, 6]),
    7: (17, [8, 8, 12, 9, 15, 16, 4, 6, 8, 11, 8, 6, 4, 16, 15, 9, 12]),
}
LARGE = {
    10: (31, [23, 11, 4, 29, 21, 23, 28, 17, 10, 1, 14, 12, 14, 20, 20, 18]),
    12: (37, [13, 9, 8, 2, 5, 36, 7, 35, 31, 12, 13, 15, 16, 27, 19, 23, 18, 13, 4]),
    13: (31, [13, 15, 20, 28, 11, 16, 23, 15, 13, 6, 13, 2, 27, 12, 1, 8]),
}


def tables():
    for k, (q, res) in SMALL.items():
        assert [scalar(n, k) % q for n in range(k + 1, k + q + 1)] == res
        assert all(res)
        print("d =", 2 * k + 1, "mod", q, res, flush=True)
    # Exercise both packing routines on a small instance against the scalar DP.
    for q in (31, 37):
        assert packed(4, q, 4) == [scalar(n, 4) % q for n in range((q + 1) // 2, q + 1)]
    for k, (q, res) in LARGE.items():
        ns = range((q + 1) // 2, q + 1)
        assert min(ns) > k and {s * n % q for n in ns for s in (1, -1)} == set(range(q))
        assert all(res) and packed(k, q) == res
        print("d =", 2 * k + 1, "mod", q, res, flush=True)


# Two-column recovery and restriction from E8 to E7


def segments(weights):
    parts = [(0, 0, 0, ())]
    for i, shift in enumerate(weights):
        d = 1 << i
        parts += [
            (
                j + d,
                h + shift,
                1 - s,
                tuple((l, q + d) for l, q in taps) + ((2 * i + s, j),),
            )
            for j, h, s, taps in parts
        ]
    return parts


def fastvec(B, ht, start, p, L=10):
    # Evaluation on two columns with at most three slots at each h-weight.
    k = len(B) // 2
    by = {t: [i for i, h in enumerate(ht) if t == h] for t in range(min(ht), max(ht) + 1, 2)}
    assert max(map(len, by.values())) <= 3 and 6 * k * pow(p - 1, 2) < pow(2, 26)
    order = sorted(range(2 * k), key=lambda j: abs(j - k))
    sgn = pow(-1, sum(i > j for l, i in enumerate(order) for j in order[l + 1 :]))
    step = [2 * (k - i) for i in order]

    def make(i, h):
        J = by.get(h - step[i], [])
        I = by[h]
        A = B[order[i]]
        return [
            sum(
                ((s * dict(A[v]).get(w, 0)) % p) << (52 * (2 + 3 * b - a))
                for b, w in enumerate(I)
                for a, v in enumerate(J)
            )
            for s in [1, -1]
        ]

    T = {h: [u for i in range(2 * k) for u in make(i, h)] for h in by}
    lo = segments(step[:L])
    hi = segments(step[L:])
    data = [0] * (1 << (2 * k))
    assert len(by[start]) == 2
    data[0] = 1 + (1 << 78)

    @lru_cache(None)
    def lowset(z):
        U = []
        for j, d, par, bits in lo:
            h = start + d + z
            if h not in T:
                continue
            a = T[h]
            U.append((j, tuple((a[i], q) for i, q in bits if a[i]), h * 2 + par))
        return U

    @lru_cache(None)
    def highs(z):
        return set(v for _, _, v in lowset(z))

    mask = (1 << 26) - 1
    for ix, (u, z, s, bits) in enumerate(hi):
        if not lowset(z):
            continue
        M = u << L
        high = {}
        for v in highs(z):
            tb = T[v // 2]
            high[v] = tuple(
                (tb[w], q << L) for i, q in bits for w in [(i + 2 * L) ^ (v & 1)] if tb[w]
            )
        for j, b, v in lowset(z):
            if not (M + j):
                continue
            y = 0
            for a, q in b:
                y += a * data[M + q]
            for a, q in high[v]:
                y += a * data[q + j]
            data[M + j] = (
                (((y >> 104) & mask) % p)
                + ((((y >> 260) & mask) % p) << 52)
                + ((((y >> 416) & mask) % p) << 104)
                + ((((y >> 130) & mask) % p) << 26)
                + ((((y >> 286) & mask) % p) << 78)
                + ((((y >> 442) & mask) % p) << 130)
            )

    x = data[-1]
    return [
        [sgn * ((x >> (52 * i + 26 * j)) & mask) % p for i in range(len(by[start + 2 * k]))]
        for j in range(2)
    ]


def gauss(M, n, p):
    R = {}
    for row in M:
        a = [x % p for x in row]
        for j, q in R.items():
            if a[j]:
                a = [(b - a[j] * c) % p for b, c in zip(a, q)]
        k = next((i for i in range(n) if a[i]), None)
        if k is None:
            assert not any(a)
        else:
            R[k] = [(b * pow(a[k], -1, p)) % p for b in a]
    return R


def dual(g):
    # Opposite weights reverse the simple raising arrows in the 56.
    elt = [
        tuple(dict(M[i]).get(i, 0) for M in [g.R[j] for j in range(g.r)]) for i in range(g.n)
    ]
    return [elt.index(neg(w)) for w in elt]


def symplectic_check(g):
    opp = dual(g)
    assert all(g.ht[opp[i]] == -g.ht[i] for i in range(g.n))
    J = [[(opp[i], pow(-1, (max(g.ht) - g.ht[i]) // 2))] for i in range(g.n)]

    same(transpose(J), scale_mat(J, -1))
    same(prod(J, J), diag([-1] * g.n))
    for A in g.R.values():
        same(prod(transpose(A), J), scale_mat(prod(J, A), -1))
    return opp


def recover(g, B, p, entries):
    """Solve weight, commutator and reflection constraints with unit pivots."""
    m = len(B) // 2
    ht = g.ht
    ids = [(i, j) for i in range(g.n) for j in range(g.n) if ht[i] == ht[j] + 2 * m]
    n = len(ids)
    opp = symplectic_check(g)

    def row():
        return [0] * (n + 1)

    M = defaultdict(row)
    for l, (i, j) in enumerate(ids):
        for a, b in g.X[i]:
            M[a, j][l] += b
        for a, c in enumerate(g.X):
            for k, b in c:
                if k == j:
                    M[i, a][l] -= b
        # The sign from the symplectic form and reversal cancel for any m.
        u = row()
        u[l] = 1
        u[ids.index((opp[j], opp[i]))] -= 1
        M["adj", l] = u
    rank = len(gauss(M.values(), n, p))
    for j, v in entries.items():
        I = [i for i, t in enumerate(ht) if t == ht[j] + 2 * m]
        assert len(v) == len(I)
        for i, a in zip(I, v):
            l = ids.index((i, j))
            u = row()
            u[l] = 1
            u[n] = a
            M["entry", l] = u
    R = gauss(M.values(), n, p)
    assert len(R) == n
    x = [0] * n
    for j in reversed(R):
        x[j] = (R[j][-1] - sum(a * b for a, b in zip(R[j], x))) % p
    assert all((sum(a * b for a, b in zip(q, x)) - q[-1]) % p == 0 for q in M.values())
    if m == 13:
        assert n == 54 and rank == 49
    return sum(dict(B[-1][i]).get(j, 0) * v for (i, j), v in zip(ids, x)) % p, x


def weights(g, ids):
    return [tuple(dict(g.R[j][i]).get(i, 0) for j in ids) for i in range(g.n)]


def index_check(g, f):
    # Rows are gradients divided by the homogeneous degree.
    A = weights(g, range(7))
    B = weights(f, [0, 1, 2, 3, 4, 5, 7])

    def J(weights, d):
        return [
            sum(t[i] * pow(sum(a * b for a, b in zip(t, g.c)), d - 1) for t in weights)
            for i in range(7)
        ]

    table = [J(A, m + 1) for m in g.exp]

    def det(M):
        if not M:
            return 1
        return sum(
            pow(-1, j) * a * det([row[:j] + row[j + 1 :] for row in M[1:]])
            for j, a in enumerate(M[0])
        )

    D = det(table)
    assert D == -(
        pow(2, 124)
        * pow(3, 31)
        * pow(5, 12)
        * pow(7, 7)
        * pow(11, 4)
        * pow(13, 2)
        * 17
        * 29
        * 1229
    )
    for m, N in [(13, Fraction(600, 29)), (17, Fraction(-109200, 1229))]:
        t = g.exp.index(m)
        z = J(B, m + 1)
        coeff = solve(list(map(list, zip(*table))), z)
        assert coeff[t] == N and not any(coeff[t + 1 :])
        assert Fraction(det(table[:t] + [z] + table[t + 1 :]), D) == N
    return D


def compare_primitive_strings(g, f, p, m):
    # E7 uses the induced pinning on vertices 1,...,6,8.
    W = []
    T = []
    for obj, L in ((g, W), (f, T)):
        w = obj.highest(m)
        for i in range(2 * m + 1):
            if i == m:
                L.append(
                    {
                        j: v % p
                        for j, v in enumerate(
                            [w.get(l, 0) for l in [0, 1, 2, 3, 4, 5, obj.r - 1]]
                        )
                        if v % p
                    }
                )
                assert obj.r == 7 or w.get(6, 0) % p == 0
            else:
                a = {}
                for j, v in w.items():
                    b = obj.roots[j - obj.r]
                    if obj.r == 8:
                        if b[6]:
                            assert b[6] > 0 or not v % p
                            continue
                        b = b[:6] + b[7:]
                    if v % p:
                        a[g.idx[b]] = v % p
                L.append(a)
            w = action(obj.f, w)
            if w:
                d = reduce(gcd, w.values(), 0)
                assert d > 0
                w = {j: a // d for j, a in w.items()}
    factors = []
    for w, t in zip(W, T):
        assert set(w) == set(t)
        s = {v * pow(w[j], -1, p) % p for j, v in t.items()}
        assert len(s) == 1
        factors.append(s.pop())
    return factors


def exact_rank(A):
    rows = {}
    for c in A:
        a = dict(c)
        while a:
            j = min(a)
            if j not in rows:
                rows[j] = a
                break
            b = rows[j]
            a = {
                k: v
                for k in a.keys() | b.keys()
                if (v := b[j] * a.get(k, 0) - b.get(k, 0) * a[j])
            }
    return len(rows)


def taylor_factor(g, m, p):
    """Determinant for changing content-one letters to divided lowerings."""
    w = g.highest(m)
    factor = 1
    for i in range(2 * m + 1):
        content = reduce(gcd, w.values(), 0)
        assert content > 0
        factor = factor * content * pow(factorial(i), -1, p) % p
        w = action(g.f, w)
    assert not w
    return factor


def degree27(g, f):
    """Recover the content-one trace over the integers modulo 29 squared."""
    D = index_check(g, f)
    print("Jacobian determinant", D, flush=True)
    for m, rank, sq in [(13, 20, 2), (17, 12, 0)]:
        X = g.module(m)[0]
        assert exact_rank(X) == rank and exact_rank(prod(X, X)) == sq
    for m, ranks in [(13, (154, 77, 28, 7)), (17, (128, 44, 8)), (19, (112, 31, 2))]:
        X = Y = f.module(m)[0]
        for rank in ranks:
            assert exact_rank(Y) == rank
            Y = prod(X, Y)
        assert not any(Y)
    cnt = Counter(g.ht)
    assert [j for j in range(27, 0, -2) for _ in range(cnt[j] - cnt[j + 2])] == [
        27,
        17,
        9,
    ]
    assert [i for i, j in enumerate(g.ht) if j == -17] == [49, 50]
    assert [i for i, j in enumerate(g.ht) if j == 9] == [13, 14, 15]
    factors = compare_primitive_strings(g, f, 29, 13)
    assert factors == [1] * 4 + [24] * 2 + [20] * 2 + [27] * 4 + [25] * 4 + [27] * 11
    prod0 = prodints(factors) % 29
    assert prod0 == 21
    scale7 = taylor_factor(g, 13, 29)
    scale8 = taylor_factor(f, 13, 29)
    assert (scale7, scale8) == (4, 14)
    for obj, top in (
        (g, {"1232212": 1, "1233211": 1}),
        (f, {"12222211": -1, "12321112": -2, "12322102": 1, "12322111": -1, "12332101": 1}),
    ):
        assert {
            "".join(map(str, obj.roots[j - obj.r])): v for j, v in obj.highest(13).items()
        } == top
    assert prod0 * scale8 % 29 == scale7
    for m in (7, 13):
        B = g.module(m)
        C = fastvec(B, g.ht, -17, 841, min(10, m))
        if m == 7:
            assert C == [[94, 271, 179], [605, 389, 1]]
            # Direct standard product in ordinary sparse columns for a small case.
            for j in (49, 50):
                data = {0: {j: 1}}
                for S in range(1 << (2 * m)):
                    w = data.pop(S, {})
                    for i in range(2 * m):
                        if S >> i & 1:
                            continue
                        dst = data.setdefault(S | 1 << i, defaultdict(int))
                        for k, v in action(B[i], w).items():
                            dst[k] += pow(-1, bin(S % (1 << i)).count("1")) * v
                assert C[j - 49] == [
                    w.get(i, 0) % 841 for i, h in enumerate(g.ht) if h == -17 + 2 * m
                ]
            continue
        assert C == [[373, 429, 210], [644, 445, 422]]
        a, _ = recover(g, B, 841, dict(zip((49, 50), C)))
        assert a == 783 and a % 29 == 0
        restricted = (a // 29) * 600 % 29
        assert restricted == 18 and restricted * prod0 % 29 == 1
        assert restricted * scale7 % 29 == scale8
        print("E7:27 mod 841", a, "E8:27 mod 29", 1, flush=True)


# Nonzero residues, prime-power exponents and the second digit


def norm_resultant(a, b):
    """Two independent Gaussian coefficient rows. Exact complex moments."""

    def block(n, r):
        # The first r shifted copies of a generic polynomial of degree n
        # give a determinant polynomial for each column subset.
        state = {0: {(0,) * (n + 1): 1}}
        for i in range(r):
            out = {}
            for S, F in state.items():
                for j in range(n + 1):
                    bit = 1 << (i + j)
                    if S & bit:
                        continue
                    G = out.setdefault(S + bit, defaultdict(int))
                    sign = pow(-1, bin(S // bit).count("1"))
                    for ex, u in F.items():
                        key = ex[:j] + (ex[j] + 1,) + ex[j + 1 :]
                        G[key] += sign * u
            state = out
        return state

    B = block(b, a)
    C = block(a, b)
    allbits = (1 << (a + b)) - 1
    D = defaultdict(int)
    for S, F in B.items():
        sign = pow(-1, sum(i for i in range(a + b) if S >> i & 1) - a * (a - 1) // 2)
        for u, c in F.items():
            for v, d in C[allbits - S].items():
                D[u + v] += sign * c * d
    weights = [comb(i, j) for i in (b, a) for j in range(i + 1)]
    return sum(
        c * c * prodints(factorial(j) * pow(t, j) for j, t in zip(u, weights))
        for u, c in D.items()
    )


def stair_data(p, r, s):
    # Nonzero residue blocks A_h, B_h in order, dimension n = sp + r.
    m = p - 1
    a = r - 1
    b = m - r
    n = s * p + r
    U = mats(n, m)
    block = lambda j: 2 * (j // p) + int(j % p >= r)
    for i, row in enumerate(U):
        for j, c in enumerate(row):
            if not c:
                continue
            h = j + i - m
            assert 0 <= h < n
            t = block(h) - block(j)
            if i <= m and t == 0:
                assert c % p == 0
            if i >= m:
                assert c % p == 0
                if t >= 2:
                    assert c % (p * p) == 0
                t0 = i - m
                assert c == pow(-1, t0) * U[m - t0][h] * prodints(
                    z * (n - z) for z in range(j + 1, h + 1)
                )
    assert (U[m][0] // p + s * pow(r, -1, p)) % p == 0
    assert comb(2 * m, m) // p % p == p - 1
    for h in range(s):
        for k in range(a + 1):
            for l in range(b + 1):
                j = k + l
                c = factorial(a) * factorial(b) // (factorial(k) * factorial(l))
                v = c * pow(-1, b - l)
                w = c * pow(-1, a - k)
                assert (U[m - 1 - j][p * h + r + l] - v) % p == 0
                assert (U[m - 1 - j][p * (h + 1) + k] - w) % p == 0
                assert (U[2 * m - j][p * h + r + l] // p + (h + 1) * v) % p == 0
                assert (U[2 * m - j][p * h + k] // p + (h - s) * w) % p == 0
    return U


def stair_leading(a, b):
    # Trace on A of the coefficient of s^m, with signed conventions
    # fixed by the matrix entries. No Gaussian variables in this test.
    m = a + b + 1
    # Apply the factors to the right of a trace ending in A.
    ans = 0
    for src in range(a + 1):
        old = {(0, src): 1}
        for j in range(2 * m):
            out = defaultdict(int)
            for (S, t), v in old.items():
                if not v:
                    continue
                for u in range((b if j % 2 == 0 else a) + 1):
                    if j % 2 == 0:
                        k = t
                        l = b - u
                        slot = m + k + l
                        sign = -(pow(-1, a - k))
                    else:
                        k = a - u
                        l = t
                        slot = k + l
                        sign = pow(-1, b - l)
                    if S >> slot & 1:
                        continue
                    c = factorial(a) * factorial(b) // (factorial(k) * factorial(l))
                    out[S | 1 << slot, u] += (
                        v * c * sign * pow(-1, bin(S % (1 << slot)).count("1"))
                    )
            old = out
        ans += old.get(((1 << (2 * m)) - 1, src), 0)
    return ans


def stair_checks():
    for b in range(8):
        assert norm_resultant(0, b) == factorial(b)
        assert norm_resultant(1, b) == factorial(b + 1)
        assert norm_resultant(2, b) == 2 * factorial(b) * (1 + b * pow(2, b))
    # The top Hankel coefficient includes the product of row and column
    # weights raised to m as described in the proof.
    for m in (2, 4, 6, 8):
        for a in range(m):
            b = m - 1 - a
            D = prodints(comb(i, j) for i in (a, b) for j in range(i + 1))
            N = norm_resultant(a, b)
            lead = stair_leading(a, b)
            assert lead == pow(-1, m // 2 + a) * pow(factorial(a) * factorial(b), m) * m * D * N
    for p, row in [
        (3, [1]),
        (5, [1, 1]),
        (7, [1, 1, 6]),
        (11, [1, 1, 2, 8, 8]),
        (13, [1, 1, 11, 5, 10, 3]),
    ]:
        assert [norm_resultant(a, p - 2 - a) % p for a in range((p - 1) // 2)] == row
    for p in (3, 5, 7, 11, 13, 17, 19):
        for r in range(1, p):
            for s in (1, 2, 3):
                stair_data(p, r, s)
        for a in range(min(3, p - 1)):
            b = p - 2 - a
            assert norm_resultant(a, b) % p != 0
    print("Two-block formulas and independent rectangular moments verified", flush=True)


def stair_polynomial(poly, m):
    # For m=2,4,6 use the independently interpolated full polynomial.
    p = m + 1
    for r in range(1, p):
        a = r - 1
        b = m - r
        lam = stair_leading(a, b) % p
        assert lam and norm_resultant(a, b) % p
        for s in range(2 * p):
            n = s * p + r
            x = sum(u * pow(n, 2 * j) for j, u in enumerate(poly))
            q, t = divmod(x, pow(p, m))
            assert t == 0 and (q + lam * (pow(s + 1, m) - pow(s, m))) % p == 0
            if s in (0, p - 1):
                assert q % p


def pm_val(n, p):
    assert n
    k = 0
    while n % p == 0:
        n //= p
        k += 1
    return k


def gen_binom(t, k):
    return comb(t, k) if t >= 0 else pow(-1, k) * comb(k - t - 1, k)


def large_exp(p, a):
    q = pow(p, a)
    orders = [0 if i % q == 0 else a - pm_val(i % q, p) for i in range(2 * q + 1)]
    sigma = sum(orders)
    assert sigma == 2 * sum(q - q // (pow(p, j)) for j in range(1, a + 1))  # count v<j
    constants = [
        (
            (1 if i == q else pow(2, -1, p))
            if i % q == 0
            else comb(q, i % q) // (pow(p, orders[i])) % p
        )
        for i in range(2 * q + 1)
    ]
    assert prodints(constants) % p == pow(4, -1, p)
    for s in range(2, min(6, p + 2)):
        n = s * q
        fac = [factorial(j) for j in range(n)]
        U = mats(n, q)
        for j in range(-q, n + q):
            h, r = divmod(j, q)
            F = [
                pow(-1, t) * gen_binom(j, q - t) * gen_binom(n - 1 - j, t) for t in range(q + 1)
            ]
            for t in range(1, q):
                z = h if r < q - t else 1 + h - s
                assert (F[t] - z * comb(q, t)) % (pow(p, orders[t] + 1)) == 0
            for i in range(2 * q + 1):
                k = j + i - q
                w = sum(F[t] * comb(q, i - t) for t in range(max(0, i - q), min(q, i) + 1))
                if 0 <= j < n and 0 <= k < n:
                    assert w * fac[k] * fac[q] == U[i][j] * fac[j]
                c = constants[i] * ((s + 1) * h + (1 - s) * (k // q + 1))
                assert (w - c * pow(p, orders[i])) % (pow(p, orders[i] + 1)) == 0
        for i, row in enumerate(U):
            t = i - q
            for j, v in enumerate(row):
                h = j + t
                if not 0 <= h < n:
                    continue
                x, r = divmod(v * fac[j], fac[h] * fac[q] * pow(p, orders[i]))
                assert r == 0
                assert x % p == constants[i] * ((s + 1) * (j // q) + (1 - s) * (h // q + 1)) % p
        if q <= 9:
            y, r = divmod(scalar(n, q), pow(fac[q], 2 * q - 1) * pow(p, sigma))
            assert r == 0 and y % p == 2 * pow(s, q - 1, p) % p
    for s in range(p):
        A, B = 1 - s, s + 1
        assert (
            pow(A, 2 * q)
            + pow(B, 2 * q)
            + 2 * sum(pow(A, j) * pow(B, 2 * q - j) for j in range(1, 2 * q))
            - 4 * pow(s, q - 1, p)
        ) % p == 0


def loop_check(q):
    # Top coefficient of X[D,X]^(2q-1) at j=0.
    shifts = list(range(-q, 0)) + list(range(1, q + 1))
    layer = {0: (0, 1)}
    for k in range(2 * q):
        out = {}
        for I, (j, y) in layer.items():
            if not y:
                continue
            for i, d in enumerate(shifts):
                bit = 1 << i
                if I & bit:
                    continue
                z = j + d
                h = 1 if k == 2 * q - 1 else z // q - j // q
                if h:
                    v = I | bit
                    out[v] = (
                        z,
                        out.get(v, (0, 0))[1] + y * h * pow(-1, bin(I % bit).count("1")),
                    )
        layer = out
    assert layer[(1 << (2 * q)) - 1] == (0, 2)


def perturb(q, H):
    # Compute (Z^2q)[jj] and the first variation, j=0, using integer pairs.
    data = {0: (0, 1, 0)}
    steps = [i for i in range(-q, q + 1) if i]
    for _ in steps:
        out = {}
        for mask, (u, a, b) in data.items():
            if not (a or b):
                continue
            h, r = divmod(u, q)
            for i, d in enumerate(steps):
                if (mask >> i) & 1:
                    continue
                w = u + d
                if w < 0:
                    continue
                t, r1 = divmod(w, q)
                coef = h + t + 1
                delta = (H[r] + H[r1]) * coef
                if h == t:
                    delta += (H[r] - H[r1]) * (1 if d < 0 else -1)
                I = mask | (1 << i)
                sgn = pow(-1, bin(mask % (1 << i)).count("1"))
                _, x, y = out.get(I, (w, 0, 0))
                out[I] = w, x + sgn * a * coef, y + sgn * (a * delta + b * coef)
        data = out
    return data[(1 << (2 * q)) - 1][1:]


def second_digit(p):
    H = [0]
    for j in range(1, p):
        H.append((H[-1] + pow(j, -1, p)) % p)
    assert H[-1] == 0
    for j in range(-2 * p, 3 * p):
        h, r = divmod(j, p)
        assert (gen_binom(j, p) - h * (1 + p * H[r])) % pow(p, 2) == 0
        for d in range(1, p + 1):
            i = p - d
            for v in (j, j - d):
                k = v + d
                num = sum(
                    comb(p, t) * comb(p, i - t) * gen_binom(k + t, p) for t in range(i + 1)
                )
                assert num == sum(
                    comb(p, t) * comb(p, p + d - t) * gen_binom(v + t, p)
                    for t in range(d, p + 1)
                )
                z = k // p + v // p + 1
                w = z * (2 + p * (H[k % p] + H[v % p] - 2 * (H[i - 1] if i else 0)))
                if v // p == k // p:
                    w += p * (H[k % p] - H[v % p])
                assert ((2 if i else 4) * num - w * comb(p, i)) % (
                    pow(p, 2 + int(i > 0))
                ) == 0, (p, v, d, num, w)

    def f(k):
        return 4 * pow(-1, k) * (k // 2)

    def g(k):
        return 2 * pow(-1, k + 1) * k

    for k in range(2 * p):
        assert f(k + 1) == f(k) + 2 * g(k)
        assert g(k + 1) == 2 - 2 * f(k) - 3 * g(k)
    for i in range(2 * p - 1):
        j = 2 * p - 2 - i
        left = (1 + (j > 0)) * f(i + 2) - pow(-1, i) * ((j > 0) * f(i + 2) + f(i + 1))
        right = (1 + (i > 0)) * f(j + 2) - pow(-1, j) * ((i > 0) * f(j + 2) + f(j + 1))
        assert left == 4 * pow(-1, i) * (i + 1) and left + right == 8 * pow(-1, i) * p
    for k in range(1, 2 * p):
        l = 2 * p - k
        for c in (f, g):
            v = 2 * c(l) * c(k) - pow(-1, k) * (c(l) * c(k - 1) + c(l - 1) * c(k))
            assert (v - (16 * l * k if k % 2 == 0 else 0)) % p == 0, (k, l, c, v)
    if p <= 7:
        for index in range(p):
            base, variation = perturb(p, [int(k == index) for k in range(p)])
            assert base == 4 * p and variation % p == 0
        for s in [p, 2 * p]:
            val, rem = divmod(
                scalar(s * p, p), pow(factorial(p), 2 * p - 1) * pow(p, 2 * p - 2)
            )
            assert rem == 0 and val % pow(p, 2) == 2 * p


def prime_power_exponent():
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        second_digit(p)
    print("Second digit for prime exponents and first variation verified", flush=True)
    for q in [3, 5, 7, 9]:
        loop_check(q)
    for p, a in [(3, 1), (5, 1), (7, 1), (11, 1), (13, 1), (3, 2), (5, 2), (3, 3)]:
        large_exp(p, a)
    print("Prime-power exponent congruences and shift identity verified", flush=True)


# Divided strings and short summands in positive characteristic


def compare_divided_strings(g, f):
    """Compare the actual divided strings, root by root, including zeros."""
    p = 29
    w = g.highest(13)
    u = f.highest(13)
    for i in range(27):
        a = {}
        for j, v in u.items():
            if not v % p:
                continue
            if j < 8:
                assert i == 13 and j != 6
                k = j - int(j > 6)
            else:
                b = f.roots[j - 8]
                assert b[6] >= 0
                if b[6] > 0:
                    continue
                k = g.idx[b[:6] + b[7:]]
            a[k] = v % p
        assert a == {j: v % p for j, v in w.items() if v % p} and a
        w = {j: v * pow(i + 1, -1, p) % p for j, v in act(g.f, w, p).items()}
        u = {j: v * pow(i + 1, -1, p) % p for j, v in act(f.f, u, p).items()}
    assert not w and not u


def null(rows, n, p):
    # Columns spanning the nullspace.
    r = {}
    for u in rows:
        v = [x % p for x in u]
        for i, w in r.items():
            if v[i]:
                a = v[i]
                v = [(b - a * c) % p for b, c in zip(v, w)]
        j = next((i for i in range(n) if v[i]), None)
        if j is not None:
            t = pow(v[j], -1, p)
            r[j] = [x * t % p for x in v]
    for j in range(n):
        if j in r:
            continue
        v = [int(i == j) for i in range(n)]
        for k in reversed(r):
            v[k] = -sum(a * b for a, b in zip(r[k], v)) % p
        yield v


def transpose(A):
    B = [[] for _ in A]
    for j, t in enumerate(A):
        for i, u in t:
            B[i].append((j, u))
    return B


def act(A, v, p):
    return {j: a % p for j, a in action(A, v).items() if a % p}


def coeff(v, w):
    return sum(w.get(i, 0) * x for i, x in v.items())


def split_module(H, G, E, F, p):
    # Split into short centered strings and free chains for F.
    # Each item is (dimension, grade, inclusion columns, projection's first row).
    N = len(F)
    FF = transpose(F)
    ans = []
    for g in sorted(set(G)):
        for a in range(1, p):
            S = [i for i in range(N) if H[i] == a - 1 and G[i] == g]
            if not S:
                continue
            L = defaultdict(lambda: [0] * len(S))
            for j, i in enumerate(S):
                for k, c in E[i]:
                    L["E", k][j] = c
                w = {i: 1}
                for t in range(a):
                    w = act(F, w, p)
                for k, c in w.items():
                    L["F", k][j] = c
            u = list(null(L.values(), len(S), p))
            if not u:
                continue
            bot = [i for i in range(N) if H[i] == 1 - a and G[i] == g]
            D = defaultdict(lambda: [0] * len(bot))
            R = []
            for i in bot:
                z = {i: 1}
                for k in range(a - 1):
                    z = act(FF, z, p)
                for k, c in act(FF, z, p).items():
                    D[k][len(R)] = c
                R.append(z)
            rows = [
                {i: sum(c * v.get(i, 0) for c, v in zip(z, R)) % p for i in S}
                for z in null(D.values(), len(bot), p)
            ]
            U = [dict(zip(S, x)) for x in u]
            while U:
                x = U.pop()
                j = next((j for j, row in enumerate(rows) if coeff(row, x) % p), None)
                if j is None:
                    continue
                P = rows.pop(j)
                c = pow(coeff(P, x), -1, p)
                P = {k: c * v % p for k, v in P.items()}

                def sub(t, w, c):
                    return {i: (v - c * w.get(i, 0)) % p for i, v in t.items()}

                rows = [sub(row, P, coeff(row, x)) for row in rows]
                U = [sub(v, x, coeff(P, v)) for v in U]
                I = [x]
                for j in range(1, a):
                    v = act(F, I[-1], p)
                    I.append({i: t * pow(j, -1, p) % p for i, t in v.items()})
                assert not act(F, I[-1], p)
                assert all(
                    all(H[i] == a - 1 - 2 * j and G[i] == g for i in v) for j, v in enumerate(I)
                )
                assert coeff(P, I[0]) % p == 1 and not act(FF, P, p)
                ans.append((a, g, I, P))
    power = diag([1] * N)
    for k in range(p - 1):
        power = reduce_mat(prod(F, power), p)
    assert not any(reduce_mat(prod(F, power), p))
    cols = [dict(c) for c in power if c]
    rank = N - len(list(null([[v.get(i, 0) for i in range(N)] for v in cols], N, p)))
    assert sum(a for a, g, I, P in ans) + p * rank == N
    # Check all projection/inclusion composites on the highest lines.
    for i, (a, g, I, P) in enumerate(ans):
        for j, (b, h, J, Q) in enumerate(ans):
            assert coeff(P, J[0]) % p == int(i == j)
    return ans


class Fusion:
    """Truncated tensor products, highest vectors and change of parentheses."""

    def __init__(self, p):
        self.p = p
        self.inv = [0] + [pow(j, -1, p) for j in range(1, p)]
        self.edges = {
            (a, b): tuple(range(abs(a - b) + 1, min(a + b, 2 * p - a - b), 2))
            for a in range(1, p)
            for b in range(1, p)
        }

    @lru_cache(None)
    def top(self, a, b, c):
        assert c in self.edges[a, b]
        t = (a + b - c - 1) // 2
        u = [1]
        for i in range(t):
            u.append(-u[-1] * (b - t + i) * self.inv[a - 1 - i] % self.p)
        return tuple(u)

    @lru_cache(None)
    def dual(self, a, b, c):
        u = self.top(a, b, c)
        v = [pow(-1, i) * comb(len(u) - 1, i) for i in range(len(u))]
        s = pow(sum(x * y for x, y in zip(u, v)), -1, self.p)
        return tuple(t * s % self.p for t in v)

    @lru_cache(None)
    def line(self, a, b, c, n):
        # Coefficients on (i,n+t-i) of the n-th divided lowering.
        t = (a + b - c - 1) // 2
        if n == 0:
            return self.top(a, b, c)
        old = self.line(a, b, c, n - 1) + (0,)
        k = self.inv[n]
        return tuple(
            (
                ((i * old[i - 1] if i else 0) + (n + t - i) * old[i]) * k % self.p
                if i < a and n + t - i < b
                else 0
            )
            for i in range(n + t + 1)
        )

    @lru_cache(None)
    def shift(self, x, y, z, t, a, b):
        # (x (y z)_a)_t -> ((x y)_b z)_t.
        u = self.top(x, a, t)
        v = self.dual(x, y, b)
        j = len(v) - 1
        return (
            sum(
                s * q * self.line(y, z, a, len(u) - 1 - i)[j - i]
                for i, (s, q) in enumerate(zip(u, v))
            )
            % self.p
        )

    @lru_cache(None)
    def cross(self, x, y, z, t, a, b):
        # ((x y)_a z)_t -> ((x z)_b y)_t.
        u = self.top(a, z, t)
        v = self.dual(x, z, b)
        l = (b + y - t - 1) // 2
        h = (x + y - a - 1) // 2
        return (
            sum(
                q * u[i + l - h] * self.line(x, y, a, i + l - h)[i]
                for i, q in enumerate(v)
                if 0 <= i + l - h < len(u)
            )
            % self.p
        )


def multiplicities(d, p):
    """Count weights over the integers and fold the characters modulo chi_p."""
    u = [Counter() for _ in range(d + 1)]
    u[0][0] = 1
    for i in range(d):
        for j in range(i, -1, -1):
            for h, v in u[j].items():
                u[j + 1][h + d - 1 - 2 * i] += v
    out = []
    for row in u:
        r = Counter()
        for j in range(max(row) + 1):
            x = (j + 1) % (2 * p)
            if x % p:
                r[min(x, 2 * p - x)] += (1 if x < p else -1) * (row[j] - row[j + 2])
        assert min(r.values()) >= 0
        out.append(dict(sorted((+r).items())))
    assert out == out[::-1] and out[0] == {1: 1} and out[1] == {d: 1}
    return out


# Exact packed arithmetic and alternating projectors


class Fields:
    """Independent nonnegative integer digits of radix 2^24."""

    def __init__(self, p):
        assert p in (29, 37, 41, 43, 47)
        self.p = p
        self.small = 4096 % p
        # Exhaustively check the scalar range after folding.
        self.magic = (1 << 16) // p
        bound = 200 * pow(46, 2) + 46
        assert bound < 1 << 24
        limit = 4095 + self.small * (bound >> 12)
        assert limit * self.magic < 1 << 24 and limit // p < 256
        for z in range(limit + 1):
            y = z - p * ((z * self.magic) >> 16)
            assert 0 <= y < 2 * p and y + 128 - p < 256
            assert y - p * ((y + 128 - p) >> 7) == z % p
            if p == 47:
                assert z * 2789 < 1 << 24 and (z * 2789 >> 17) == z // p < 128

    @lru_cache(None)
    def masks(self, n):
        unit = ((1 << (24 * n)) - 1) // 16777215
        return unit * 4095, unit * 255, unit, unit * 127

    def norm(self, x, n):
        a, b, u, c = self.masks(n)
        z = (x & a) + self.small * ((x >> 12) & a)
        if self.p == 47:
            return z - 47 * (((z * 2789) >> 17) & c)
        y = z - self.p * (((z * self.magic) >> 16) & b)
        return y - self.p * (((y + u * (128 - self.p)) >> 7) & u)

    def dot(self, coefs, rows, n):
        assert len(coefs) == len(rows) <= 200
        a = 0
        for c, r in zip(coefs, rows):
            a += c * r
        return self.norm(a, n)


def digits(row, n):
    return row.to_bytes(3 * n, "little")[::3]


def pack(w):
    b = bytearray(len(w) * 3)
    b[::3] = w
    return int.from_bytes(b, "little")


def product_blocks(f, d, prev, old, J, Q, fields):
    # The matrix Q[b,c] @ J[a,c] has old[b] rows and old[a] columns.
    # Concatenating all the applicable a blocks amortizes the row operations.
    N = {}
    for c, r in prev.items():
        ids = [j for j in f.edges[c, d] if j in old]
        n = sum(old[j] for j in ids)
        rows = [0] * r
        for j in reversed(ids):
            s = old[j] * 24
            rows = [(v << s) + w for v, w in zip(rows, J[j, c])]
        for b in ids:
            out = [fields.dot(row, rows, n).to_bytes(3 * n, "little") for row in Q[b, c]]
            j = 0
            for a in ids:
                h = j + old[a] * 3
                N[b, a, c] = [int.from_bytes(v[j:h], "little") for v in out]
                j = h
    return N


def idempotent(f, d, k, t, ids, old, N, fields):
    # The normalized exterior projector restricted to the preceding wedge.
    mid = f.inv[k]
    left = 0
    M = []
    ncols = sum(old[a] for a in ids)
    assert len(ids) <= 200
    for b in ids:
        r = old[b]
        rows = [0] * r
        assert len(f.edges[b, d]) <= 200
        for a in reversed(ids):
            q = 24 * old[a]
            rows = [v << q for v in rows]
            for c in f.edges[b, d]:
                block = N.get((b, a, c))
                if block is not None:
                    w = (mid - 1) * f.cross(c, d, d, t, a, b) % f.p
                    if w:
                        rows = [x + w * y for x, y in zip(rows, block)]
        M.extend(fields.norm(s + (mid << (24 * (left + j))), ncols) for j, s in enumerate(rows))
        left += r
    assert left == len(M) == ncols
    return M


def elimination(M, r, fields):
    # The rank is known from the exterior character. Use the first r
    # independent rows in scan order, with the first available pivot.
    p = fields.p
    n = len(M)
    assert r <= 200
    U = []
    for w in M:
        for pos, row in U:
            k = (w >> pos) & 16777215
            if k % p:
                w += (-k % p) * row
        w = fields.norm(w, n)
        if w:
            j = 24 * (((w & -w).bit_length() - 1) // 24)
            c = pow((w >> j) & 255, -1, p)
            U.append((j, fields.norm(c * w, n)))
            if len(U) == r:
                break
    assert len(U) == r
    R = []
    for j, w in reversed(U):
        x = w
        for pos, row in R:
            a = (w >> pos) & 255
            if a:
                x += (p - a) * row
        R.append((j, fields.norm(x, n)))
    return R[::-1]


def new_level(f, d, k, mults, J, Q, fields):
    prev, old, cur = mults[k - 2 : k + 1]
    N = product_blocks(f, d, prev, old, J, Q, fields)
    newJ = {}
    newQ = {}
    for t, r in cur.items():
        ids = [j for j in f.edges[t, d] if j in old]
        M = idempotent(f, d, k, t, ids, old, N, fields)
        n = len(M)
        pairs = elimination(M, r, fields)
        # The columns at pivot indices are the injection. The corresponding
        # echelonized rows are the projection. The pivot order is fixed.
        block = b"".join(digits(w, n) for w in M)
        v = b"".join(block[j // 24 :: n] for j, q in pairs)
        u = [digits(q, n) for j, q in pairs]
        # Certify both matrix identities even at the largest multiplicities.
        # JQ can be checked one packed row at a time. QJ is split into
        # chunks so the length bound remains independent of n.
        injection = [v[i::n] for i in range(n)]
        packed = [pack(x) for x in injection]
        echelon = [row for _, row in pairs]
        for j, vec in enumerate(injection):
            assert fields.dot(vec, echelon, n) == M[j]
        for j, row in enumerate(u):
            z = 0
            for i in range(0, n, 200):
                z += fields.dot(row[i : i + 200], packed[i : i + 200], r)
            assert (n + 199) // 200 <= 200
            assert fields.norm(z, r) == 1 << (24 * j)
        if n <= 32:
            # Independent unpacked check of M=JQ and QJ=I in small blocks.
            piv = [j // 24 for j, q in pairs]
            P = [block[j * n : (j + 1) * n] for j in range(n)]
            assert all(
                sum(z[h] * row[b] for h, row in zip(piv, u)) % f.p == z[b]
                for z in P
                for b in range(n)
            )
            assert all(
                sum(row[k] * P[k][h] for k in range(n)) % f.p == int(i == j)
                for i, row in enumerate(u)
                for j, h in enumerate(piv)
            )
        pos = 0
        for c in ids:
            h = pos + old[c]
            newQ[t, c] = [a[pos:h] for a in u]
            newJ[t, c] = packed[pos:h]
            pos = h
    return newJ, newQ


# Action on representations and the normalized trace


def trace_blocks(f, d, V, S):
    # Act on the rightmost vector first. Every elementary composition
    # V_j tensor W -> V_t is evaluated on a highest column.
    p = f.p
    assert d == len(S) < p
    edges = defaultdict(list)
    D = [a for a, g, I, P in V]
    for j, (a, g, I, _) in enumerate(V):
        for t, (b, h, _, P) in enumerate(V):
            if b not in f.edges[a, d]:
                continue
            u = f.top(a, d, b)
            c = sum(s * coeff(P, action(S[len(u) - 1 - k], I[k])) for k, s in enumerate(u)) % p
            if c:
                edges[j].append((t, c))
    return D, edges


SIZES = {(35, 37): (36, 1), (35, 43): (21558, 128), (39, 47): (39944, 198)}
# Reproducibility checks of the elementary action.
TRANSITIONS = {
    (56, 35, 37): [[(28, 17)], [(18, 27)], [(10, 15)]],
    (248, 35, 43): [[(35, 33)], [(23, 42), (35, 31)], [(15, 25), (23, 4)], [(3, 10), (15, 7)]],
    (248, 39, 47): [
        [(39, 39)],
        [(27, 25), (39, 36)],
        [(23, 44), (27, 3)],
        [(15, 4), (23, 31), (27, 2)],
        [(3, 12), (15, 41)],
    ],
}


def fused_trace(p, d, modules, progress=False):
    """Compute multiple traces in the same orientation on a single string.
    Each module is paired with its own matrix realization of the letters.
    """
    f = Fusion(p)
    assert all(len(B) == d for _, B in modules)
    fields = Fields(p)
    u = multiplicities(d, p)
    peak = max(max(r.values()) for r in u)
    assert peak <= 200
    if (d, p) in SIZES:
        assert (sum(sum(t.values()) for t in u), peak) == SIZES[d, p]
    J = {(d, 1): [1]}
    Q = {(d, 1): [bytes([1])]}
    cases = []
    for V, B in modules:
        D, U = trace_blocks(f, d, V, B)
        key = (len(B[0]), d, p)
        if key in TRANSITIONS:
            assert [[(D[t], c) for t, c in U[j]] for j in range(len(D))] == TRANSITIONS[key]
        assert max(len(f.edges[a, d]) for a in range(1, p)) * len(D) <= 200
        data = {(j, t, d): bytes([v]) for j in range(len(D)) for t, v in U[j]}
        cases.append([D, U, data])
    if d <= 9:
        lift = {(d, 0): {1: 1}}
    for k in range(2, d + 1):
        J, Q = new_level(f, d, k, u, J, Q, fields)
        if d <= 9:
            lift = lift_small(f, d, k, u, J, lift)
        for case in cases:
            D, U, data = case
            out = {}
            for (j, l, a), vec in data.items():
                for b in f.edges[a, d]:
                    if (b, a) not in J:
                        continue
                    y = fields.dot(vec, J[b, a], u[k][b])
                    if not y:
                        continue
                    for t, s in U[l]:
                        if D[t] in f.edges[D[j], b]:
                            c = s * f.shift(D[j], a, d, D[t], b, D[l]) % p
                            if c:
                                key = j, t, b
                                out[key] = out.get(key, 0) + c * y
            case[2] = {
                (j, t, b): digits(fields.norm(x, u[k][b]), u[k][b])
                for (j, t, b), x in out.items()
            }
        if progress and k in (15, 20, 25):
            print("  exterior power", k, "of", d, flush=True)
    result = []
    for D, U, data in cases:
        values = [data.get((j, j, 1), [0])[0] for j in range(len(D))]
        result.append((D, values, sum(x * y for x, y in zip(values, D)) % p))
    if d <= 9:
        orient = lift[1, 0][(1 << d) - 1] % p
        assert orient
        for (_, B), (_, _, val) in zip(modules, result):
            # The recurrence appends the last tensor argument on the left.
            assert val * factorial(d) % p == pow(-1, d // 2) * orient * direct(B, p) % p
    return result


def actual_string(g, m, p):
    assert 2 * m + 1 < p
    w = g.highest(m)
    check = {
        (7, 17): {"2343212": 1},
        (8, 17): {"12333212": -1, "12432212": 1, "13432112": -1, "23432102": 1},
        (8, 19): {"12443212": 1, "13433212": -1, "23432212": 1},
    }
    if (g.r, m) in check:
        assert {"".join(map(str, g.roots[i - g.r])): v for i, v in w.items()} == check[g.r, m]
    B = []
    for j in range(2 * m + 1):
        v = reduce_mat(lincomb([(b, g.R[i]) for i, b in w.items()], g.n), p)
        assert any(v)
        if j:
            same(reduce_mat(bracket(g.Y, B[-1]), p), reduce_mat(scale_mat(v, j), p))
        B.append(v)
        w = {i: c * pow(j + 1, -1, p) % p for i, c in act(g.f, w, p).items()}
    assert not w
    return B


def module(g, m, p):
    return split_module(g.ht, [0] * g.n, g.X, g.Y, p), actual_string(g, m, p)


def direct(B, p):
    # Ordinary subset expansion of the alternating trace, for small tests.
    out = {0: diag([1] * len(B[0]))}
    for mask in range(1, 1 << len(B)):
        terms = []
        v = mask
        sign = 1
        while v:
            bit = v & -v
            v -= bit
            terms.append((sign, prod(B[bit.bit_length() - 1], out[mask - bit])))
            sign = -sign
        out[mask] = reduce_mat(lincomb(terms, len(B[0])), p)
    return tr(out[mask]) % p


def lift_small(f, d, k, u, J, lift):
    # Realize the chosen highest vectors in the usual exterior monomials.
    # Used only to compare with ordinary alternation in small degrees.
    p = f.p
    new = {}
    for (a, i), w in lift.items():
        D = [w]
        for j in range(1, a):
            X = defaultdict(int)
            for mask, q in D[-1].items():
                for b in range(d - 1):
                    if (mask >> b) & 3 == 1:
                        X[mask + (1 << b)] += q * (b + 1)
            D.append({m: b * f.inv[j] % p for m, b in X.items()})
        for t, r in u[k].items():
            if (t, a) not in J:
                continue
            top = f.top(a, d, t)
            block = defaultdict(int)
            for j, v in enumerate(top):
                last = len(top) - 1 - j
                for mask, q in D[j].items():
                    if not (mask >> last) & 1:
                        block[mask + (1 << last)] += (
                            v * q * pow(-1, bin(mask >> last).count("1"))
                        )
            for h, b in enumerate(digits(J[t, a][i], r)):
                X = new.setdefault((t, h), defaultdict(int))
                if b:
                    for w, v in block.items():
                        X[w] = (X[w] + b * v) % p
    return new


# Classical controls and the complete list of certificates


def classical(n, m, p):
    E = [[(j - 1, 1)] if j else [] for j in range(n)]
    F = [[(j + 1, (j + 1) * (n - 1 - j))] if j < n - 1 else [] for j in range(n)]
    H = [n - 1 - 2 * j for j in range(n)]
    same(bracket(E, F), diag(H))
    V = split_module(H, [0] * n, E, F, p)
    M = diag([1] * n)
    for i in range(m):
        M = prod(E, M)
    B = [M]
    for i in range(1, 2 * m + 1):
        M = reduce_mat(scale_mat(bracket(F, M), pow(i, -1, p)), p)
        B.append(M)
    assert not any(reduce_mat(bracket(F, M), p))
    return V, B


def classical_controls():
    for p in (29, 37, 41, 43, 47):
        assert all(p % i for i in range(2, p))
        u = multiplicities(p - 2, p)
        assert all(a == {(p - 1 - j if j % 2 else j + 1): 1} for j, a in enumerate(u))
        fields = Fields(p)
        w = bytes((j * 17) % p for j in range(251))
        z = bytes((j * 29 + 3) % p for j in range(251))
        assert digits(fields.norm(pack(w) * 46 * 200 + pack(z), len(w)), len(w)) == bytes(
            (x * 46 * 200 + y) % p for x, y in zip(w, z)
        )
    for d in (3, 5, 7, 9):
        m = d // 2
        vals = fused_trace(37, d, [classical(n, m, 37) for n in (m + 1, m + 2)])
        assert all(v for D, u, v in vals)
    for p, d, n, want in [(37, 33, 17, 23), (37, 35, 18, 19), (41, 39, 20, 21)]:
        a = fused_trace(p, d, [classical(k, d // 2, p) for k in (n, p - n)])
        assert all(
            D == [k] and u == [want] and v == k * want % p
            for (D, u, v), k in zip(a, (n, p - n))
        )
    # Endpoint identities for the upper shift and its transpose.
    for n in (3, 5, 7, 17, 19):
        J = [[(j - 1, 1)] if j else [] for j in range(n)]
        K = transpose(J)
        U, V = J, K
        for i in range(1, n):
            assert not U[0] and not transpose(V)[0]
            assert V[0] == [(i, 1)] and transpose(U)[0] == [(i, 1)]
            U, V = prod(U, J), prod(V, K)
    print("Small ordinary alternations, packed arithmetic and classical cases OK", flush=True)


def composite_traces(g, witness):
    """Compute the normalized alternating-line trace for every composite degree.
    Model 0 denotes the E7 adjoint, and model 7 is its 56-dimensional module.
    All representations in a row use the same exterior-power orientation.
    """
    for m, p, rows in [
        (4, 43, [(6, [1, 9, 17], [0, 20, 27], 37)]),
        (
            7,
            43,
            [
                (6, [1, 9, 17], [0, 25, 16], 24),
                (7, [10, 18, 28], [15, 42, 34], 9),
                (8, [3, 15, 23, 35], [19, 16, 37, 20], 42),
            ],
        ),
        (
            13,
            29,
            [(0, [3, 11, 15, 19, 27], [0, 0, 27, 0, 0], 28), (7, [10, 18, 28], [0, 0, 0], 0)],
        ),
        (
            17,
            37,
            [
                (7, [10, 18, 28], [0, 4, 0], 35),
                (0, [3, 11, 15, 19, 23, 27, 35], [0, 0, 0, 33, 0, 0, 0], 35),
            ],
        ),
        (17, 43, [(8, [3, 15, 23, 35], [4, 20, 10, 25], 41)]),
        (19, 47, [(8, [3, 15, 23, 27, 39], [16, 8, 45, 25, 5], 5)]),
    ]:
        d = 2 * m + 1
        mods = [module(g[r], m, p) for r, *_ in rows]
        result = fused_trace(p, d, mods, m >= 17 and p >= 43)
        for (r, D, B, want), value, (_, letters) in zip(rows, result, mods):
            assert value == (D, B, want), (r, d, p, value)
            if d in (9, 15):
                # Compare the ordered Taylor trace to the projector orientation.
                cyclic = height_trace(letters, g[r].ht, p)
                assert cyclic == {(6, 9): 15, (6, 15): 9, (7, 15): 41, (8, 15): 5}[r, d]
                assert cyclic * (34 if d == 9 else 17) % p == value[2]
            if r and value[2]:
                witness["E%d" % r, d] = (value[2], p)
            if r == 6 and d == 15:
                witness["F4", d] = (value[2], p)
            print("E%d degree %d in %d, mod %d" % (r or 7, d, g[r].n, p), value, flush=True)
        if d == 27:
            assert (result[0][2] + 2 * result[1][2]) % p == 28
            witness["E7", d] = (result[0][2], p)
            witness["E8", d] = ((result[0][2] + 2 * result[1][2]) % p, p)
            print("E8 degree 27 via grade-zero projection OK", flush=True)


def check_coverage(witness):
    """Compare the computed nonzero values with the full list of primitive degrees."""
    degrees = {
        "G2": (3, 11),
        "F4": (3, 11, 15, 23),
        "E6": (3, 9, 11, 15, 17, 23),
        "E7": (3, 11, 15, 19, 23, 27, 35),
        "E8": (3, 15, 23, 27, 35, 39, 47, 59),
    }
    expected = {(t, d) for t in degrees for d in degrees[t]}
    assert len(expected) == 27 and set(witness) == expected
    for t, ds in degrees.items():
        for d in ds:
            value, p = witness[t, d]
            assert value and (p == 0 if d == 3 else 0 < value < p)
            ring = "over Z" if not p else "mod %d" % p
            print("%s  degree %2d  %6d  %s" % (t, d, value, ring))
    print("All 27 exceptional pairs verified.", flush=True)


def main():
    start = monotonic()
    classical_controls()
    prime_power_exponent()
    stair_checks()
    small_checks()
    tables()
    witness = {}
    models = exceptional(witness)
    degree27(models[7], models[8])
    composite_traces(models, witness)
    check_coverage(witness)
    print("Verification time %.2f s" % (monotonic() - start))
    print("PASS")


if __name__ == "__main__":
    main()
