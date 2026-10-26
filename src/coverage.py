"""Coverage at a fixed number of independent draws; no extrapolation beyond a bank."""
from itertools import product
from math import comb
import numpy as np

def hit_probability(count, n, k):
    if not (isinstance(n, (int, np.integer)) and 0 <= k <= n):
        raise ValueError('Require integer 0 <= k <= n.')
    count = np.asarray(count)
    if np.any(count != np.floor(count)) or np.any((count < 0) | (count > n)):
        raise ValueError('Counts must be integers in [0,n].')
    table = np.array([1.0 - (comb(n-c, k) / comb(n, k) if n-c >= k else 0.0)
                      for c in range(n+1)])
    return table[count.astype(int)]

def coverage(counts, n, k):
    counts = np.asarray(counts)
    if np.any(np.sum(counts, axis=-1) > n):
        raise ValueError('Valid-structure counts cannot sum to more than n.')
    return hit_probability(counts, n, k).sum(axis=-1)

def truth(q_valid, k):
    q = np.asarray(q_valid, dtype=float)
    if np.any(q < 0) or np.any(q.sum(axis=-1) > 1+1e-12) or k < 0:
        raise ValueError('Invalid probabilities or k.')
    return (1-(1-q)**k).sum(axis=-1)

def binomial_tail(n, m, p):
    return sum(comb(n,c)*p**c*(1-p)**(n-c) for c in range(m,n+1))

def retained_probabilities(q, n, m):
    # q has shape (prompts, checkpoints, valid structures).
    p = np.asarray(q).sum(axis=-1)
    return np.array([np.prod([binomial_tail(n,m,v) for v in row]) for row in p])

def exact_selected_mean(values, inclusion):
    """Expected selected average, conditional on a nonempty set, by mask enumeration."""
    values, inclusion = np.asarray(values), np.asarray(inclusion)
    total = mass = 0.0
    for bits in product([False, True], repeat=len(values)):
        mask = np.array(bits)
        prob = np.prod(np.where(mask, inclusion, 1-inclusion))
        if mask.any():
            total += prob * values[mask].mean()
            mass += prob
    return total/mass if mass > 0 else float('nan'), mass

def conditional_reused_coverage(q, n, m, k):
    """E[coverage(A,K) | successes(A)>=m], exact under the finite model."""
    q = np.asarray(q, dtype=float)
    p = q.sum()
    tail = binomial_tail(n,m,p)
    if tail == 0:
        return float('nan')
    if p == 0:
        return 0.0
    result = 0.0
    for c in range(m,n+1):
        prob_c = comb(n,c)*p**c*(1-p)**(n-c)/tail
        expected = 0.0
        for r in q/p:
            miss = sum(comb(c,h)*comb(n-c,k-h)/comb(n,k) * (1-r)**h
                       for h in range(max(0,k-(n-c)), min(c,k)+1))
            expected += 1-miss
        result += prob_c * expected
    return result
