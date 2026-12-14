"""Reproduce the finite calculations in When Multi-Label Logistic Loss Fails for Dice.

Run with Python 3.10+ and the standard library. All checks use fractions.
The numerical checks illustrate the general proofs in the paper.
"""
from fractions import Fraction as F
from math import comb, prod


def dice(a, y):
    """Encode sets as bit masks, with the first label in the highest bit."""
    return (F(2 * (a & y).bit_count(), a.bit_count() + y.bit_count())
            if a | y else F(1))


def weights(p, C):
    """Unnormalized masses work too. The constant shift scales with their sum."""
    return [sum(mass * (C - 1 + dice(a, y)) for y, mass in enumerate(p))
            for a in range(len(p))]


def optimum(w):
    d = len(w).bit_length() - 1
    return tuple(sum(v for a, v in enumerate(w) if a & (1 << i)) / sum(w)
                 for i in reversed(range(d)))


def winner(w):
    assert w.count(max(w)) == 1
    return w.index(max(w))


def two_labels():
    p = (0, 0, F(5, 9), F(4, 9))
    u = weights(p, 1)
    assert u == [F(x, 27) for x in (0, 8, 23, 22)]
    assert winner(u) == 2 and max(u) - u[3] == F(1, 27)
    S = sum(1 - dice(a, y) for a in range(4) for y in range(4))
    assert S == F(28, 3)
    for C, expected in [(1, (F(45, 53), F(30, 53))),
                        (S, (F(495, 953), F(480, 953)))]:
        w = weights(p, C)
        q = optimum(w)
        assert q == expected and min(q) > F(1, 2)
        # Reconstruct the softmax from exp(2h_i) = q_i/(1-q_i).
        odds = [v / (1 - v) for v in q]
        raw = [prod(r for bit, r in zip((2, 1), odds) if a & bit)
               for a in range(4)]
        s = [F(r, sum(raw)) for r in raw]
        assert s[0] * s[3] == s[1] * s[2]
        for bit in (2, 1):
            # The derivative in the signed-score coordinate is zero.
            gradient = sum((sum(w) * s[a] - w[a]) * (1 if a & bit else -1)
                           for a in range(4))
            assert gradient == 0
        print(f"C={C}: q*=({q[0]}, {q[1]}), prediction 11, Dice regret 1/27")

    w, v = weights((2, 3, 14, 9), 1), weights((2, 9, 22, 3), 1)
    assert [3*x for x in w] == [6, 27, 60, 61]
    assert [3*x for x in v] == [6, 33, 72, 71]
    assert optimum(w) == optimum(v) == (F(11, 14), F(8, 14))
    assert (winner(w), winner(v)) == (3, 2)
    print("Same optimum, different Bayes actions: 11 and 10")


def threshold(d):
    # The common factor 2**(1-d) cancels from equation (6).
    A = sum(F(2*k*comb(d-1, k), (d-1)*(k+1)*(k+2)) for k in range(d))
    B = sum(F(2*d*comb(d-1, k), (d+k)*(d+k+1)) for k in range(d))
    return A / (A + B)


def many_labels():
    assert threshold(2) == F(1, 4)
    for d in range(2, 12):
        first, full = 1 << (d-1), (1 << d) - 1
        # Directly enumerate pairs of predictions differing in the last bit.
        A = sum(dice(a, first) - dice(a+1, first) for a in range(0, full, 2))
        B = sum(dice(a+1, full) - dice(a, full) for a in range(0, full, 2))
        cut = threshold(d)
        assert A / (A+B) == cut
        t = (cut + F(1, 2)) / 2
        u = [(1-t)*dice(a, first) + t*dice(a, full) for a in range(full+1)]
        assert winner(u) == first and min(optimum(u)) > F(1, 2)
        assert max(u) - u[full] == (1-2*t)*F(d-1, d+1)
    print("Figure 1 (d, threshold rounded to seven decimal places)")
    for j in range(1, 10):
        d = 2**j
        cut = threshold(d)
        assert 0 < cut < min(F(1, 2), F(8, d+7))
        print(f"{d:3d}  0.{round(10**7 * cut):07d}")


def solve(rows):
    """Gauss-Jordan elimination of an augmented matrix with rational entries."""
    for i in range(len(rows)):
        j = next(j for j in range(i, len(rows)) if rows[j][i])
        rows[i], rows[j] = rows[j], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j, row in enumerate(rows):
            if j != i:
                rows[j] = [x - row[i]*y for x, y in zip(row, rows[i])]
    return [row[-1] for row in rows]


def shared_minimizer(d):
    """Construct the two full-support laws of Theorem 5 for each shift."""
    n = 2**d
    a, b = n//2, 3*n//4
    p = [F(1, 100*n)] * n
    p[a] += F(99, 200)
    p[b] += F(99, 200)
    u = weights(p, 1)
    eta = F(3, 2)*(u[b] - u[a])
    p[a] += eta
    p[b] -= eta
    u = weights(p, 1)
    assert u[a] == u[b] == max(u) and u.count(max(u)) == 2
    gap = u[a] - max(x for x in u if x < u[a])
    S = sum(1 - dice(A, Y) for A in range(n) for Y in range(n))
    sizes = range(d+1)
    for C in (F(1), S):
        # A column averages over a uniform set of size s. Solve for total
        # mass on each layer, then spread that mass over its individual sets.
        M = [[C-1+(F(2*k*s, d*(k+s)) if k+s else 1) for s in sizes]
             for k in sizes]
        r = [F(1), F(-2, d), F(1, comb(d, 2))] + [F(0)]*(d-2)
        z = solve([row + [r[k]] for k, row in enumerate(M)])
        v = [z[i.bit_count()]/comb(d, i.bit_count()) for i in range(n)]
        assert weights(v, C) == [r[i.bit_count()] for i in range(n)]
        eps = min(gap/4, min(p)/(2*max(map(abs, v))))
        reports = []
        for sign, target in [(1, b), (-1, a)]:
            masses = [x + sign*eps*y for x, y in zip(p, v)]
            law = [x/sum(masses) for x in masses]
            assert min(law) > 0 and sum(law) == 1
            assert winner(weights(law, 1)) == target
            reports.append(optimum(weights(law, C)))
        assert reports[0] == reports[1]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all exact checks are enabled.")
    two_labels()
    many_labels()
    for dimension in range(2, 7):
        shared_minimizer(dimension)
    print("All checks passed, including full-support pairs for d=2,...,6.")
