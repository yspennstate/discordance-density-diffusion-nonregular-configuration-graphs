#!/usr/bin/env python3
"""Independent verification checks; imports no companion implementation.

Run: python3 -W error independent_audit.py
Exact checks use fractions; spectral/semigroup checks use numpy/scipy.
Finite tests supplement, and do not prove, the asymptotic arguments.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product, combinations
from pathlib import Path
from hashlib import sha256
import json
from math import exp
import numpy as np
from scipy.linalg import eigh


def tree_derivatives(q):
    """Average Q_K^j 1, j=0..3, by enumerating finite tree completions.

    Reveal both roots and every non-root neighbor of either root. Give each
    such neighbor its sampled degree, completed with pendant leaves. Up to
    two moves from the original pair, any newly added leaf is at distance
    three from the other walker. Its killing rate is zero, so its arbitrary
    degree cannot affect Q_K^3 1 at the original pair.
    """
    total = [F(0) for _ in range(4)]
    mass, cases = F(0), 0
    for a, b in product(q, repeat=2):
        for children in product(q, repeat=a+b-2):
            degrees = [a, b, *children]
            adj = [set() for _ in degrees]
            def edge(x, y):
                adj[x].add(y)
                adj[y].add(x)
            edge(0, 1)
            for j in range(a+b-2):
                v = j+2
                edge(0 if j < a-1 else 1, v)
                for _ in range(degrees[v]-1):
                    leaf = len(adj)
                    adj.append(set())
                    degrees.append(1)
                    edge(v, leaf)
            assert all(len(adj[x]) == degrees[x] for x in range(len(adj)))
            @lru_cache(None)
            def power(k, x, y):
                if x == y:
                    return F(0)
                if k == 0:
                    return F(1)
                return (-2*power(k-1, x, y)
                        +sum((power(k-1,z,y)/degrees[x] for z in adj[x]), F(0))
                        +sum((power(k-1,x,z)/degrees[y] for z in adj[y]), F(0)))
            weight = q[a]*q[b]
            for d in children:
                weight *= q[d]
            for k in range(4):
                total[k] += weight*power(k, 0, 1)
            mass += weight
            cases += 1
    assert mass == 1
    return {"cases":cases, "derivatives":[str(x) for x in total]}


def graph_from_edges(n, edges):
    a = [[0]*n for _ in range(n)]
    for x, y in edges:
        a[x][y] += 1
        a[y][x] += 1
    return a


def uniformized_action(generator, initial, t, rate):
    """Poisson series for exp(t*generator) initial, without dense expm."""
    discrete = np.eye(len(generator))+generator/rate
    assert discrete.min() >= -2e-10
    assert discrete.sum(axis=1).max() <= 1+2e-10
    vector = initial.copy()
    poisson = exp(-rate*t)
    answer = poisson*vector
    for k in range(1,257):
        vector = np.einsum('ij,j...->i...',discrete,vector)
        poisson *= rate*t/k
        answer += poisson*vector
    assert poisson < 1e-100
    return answer


def exact_voter_check(a):
    """Independently enumerate voter updates, then compare algebraic forms."""
    n = len(a)
    degrees = list(map(sum, a))
    assert min(degrees) > 0
    volume = sum(degrees)
    pi = [F(d, volume) for d in degrees]
    states = list(product((0,1), repeat=n))
    def observables(state):
        z = sum((pi[x]*state[x] for x in range(n)), F(0))
        discordance = F(sum(a[x][y]*(state[x] != state[y])
                            for x in range(n) for y in range(n)), volume)
        return z, discordance
    initial_means = {}
    for state in states:
        z, discordance = observables(state)
        drift, bracket, lz2, lz1mz = F(0), F(0), F(0), F(0)
        for x in range(n):
            for y in range(n):
                if not a[x][y]:
                    continue
                after = list(state)
                after[x] = state[y]
                znew, _ = observables(after)
                rate = F(a[x][y], degrees[x])
                drift += rate*(znew-z)
                bracket += rate*(znew-z)**2
                lz2 += rate*(znew*znew-z*z)
                lz1mz += rate*(znew*(1-znew)-z*(1-z))
        formula = F(sum(degrees[x]*a[x][y]*(state[x] != state[y])
                        for x in range(n) for y in range(n)), volume**2)
        assert drift == 0
        assert bracket == formula == lz2 == -lz1mz
        initial_means[state] = discordance
    simple = all(a[x][x] == 0 for x in range(n)) and max(map(max,a)) <= 1
    for u in [F(0), F(1,7), F(1,2), F(1)]:
        mean = sum((u**sum(s)*(1-u)**(n-sum(s))*v
                    for s,v in initial_means.items()), F(0))
        var = sum((u**sum(s)*(1-u)**(n-sum(s))*(v-mean)**2
                   for s,v in initial_means.items()), F(0))
        assert var <= 4*sum(x*x for x in pi)
        if simple:
            m = F(volume,2)
            v = u*(1-u)
            edge_prob = 2*v
            proposed = (m*edge_prob*(1-edge_prob)
                        +2*sum(d*(d-1)//2 for d in degrees)*v*(1-4*v))/m**2
            assert var == proposed
    return len(states)


def spectral_check(a):
    """Compute in reversible L2, including all loop mass in both edge laws."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    d = a.sum(axis=1)
    p = a/d[:,None]
    pi = d/d.sum()
    mu = np.outer(pi,pi).ravel()
    q = p-np.eye(n)
    gap = eigh(-np.sqrt(pi)[:,None]*q/np.sqrt(pi)[None,:], eigvals_only=True)[1]
    full = np.kron(q,np.eye(n))+np.kron(np.eye(n),q)
    mask = (1-np.eye(n)).astype(bool).ravel()
    idx = np.flatnonzero(mask)
    killed = full[np.ix_(idx,idx)]
    mub = mu[idx]
    symmetric = -np.sqrt(mub)[:,None]*killed/np.sqrt(mub)[None,:]
    eigenvalues, vectors = eigh(symmetric)
    lam = eigenvalues[0]
    phi = np.zeros(n*n)
    phi[idx] = vectors[:,0]/np.sqrt(mub)
    phi /= mu@phi
    vphi = mu@((phi-1)**2)
    c = 1/(mu@(phi*phi))
    s2 = pi@pi
    assert 0 < lam < gap
    tol = 2e-10
    assert lam <= 2*s2/(1-s2)+tol
    assert eigenvalues[1] >= gap-tol
    assert vphi <= lam/(gap-lam)+tol
    flux = 2*np.sum((pi*pi)[:,None]*p*phi.reshape(n,n))
    assert abs(lam-flux) < tol
    meeting_mean = mub@np.linalg.solve(-killed,np.ones(len(idx)))
    remainder = meeting_mean-c/lam
    assert -tol <= remainder <= vphi/gap+tol
    nue = (a/a.sum()).ravel()
    nuw = ((pi*pi)[:,None]*p/s2).ravel()
    max_ratio = 0.
    for nu in [nue,nuw]:
        density = nu/mu
        density_norm = np.sqrt(mu@(density*density))
        centered_norm = np.sqrt(mu@((density-1)**2))
        for t in [0,0.01,0.2,1,4,12]:
            # Independent semigroup computation by Poisson uniformization.
            # Avoids a platform warning in scipy's dense Pade expm backend.
            survival = nu[idx]@uniformized_action(killed,np.ones(len(idx)),t,2)
            matched = np.exp(-lam*t)*(nu@phi)
            smoothing_rhs = (1+np.exp(-gap*t)*centered_norm)*np.sqrt(vphi)
            assert abs(matched-survival) <= smoothing_rhs+tol
            spectral_rhs = density_norm*np.sqrt(vphi)*np.exp(-gap*t)
            assert abs(c*matched-survival) <= spectral_rhs+tol
            max_ratio = max(max_ratio, abs(matched-survival)/smoothing_rhs)
    return {"n":n,"gap":float(gap),"lambda":float(lam),
            "flux_residual":float(abs(lam-flux)),"mean_meeting":float(meeting_mean),
            "mean_remainder":float(remainder),"max_smoothing_ratio":float(max_ratio)}


def dynamic_check(a):
    a = np.asarray(a,dtype=float)
    n = len(a)
    d = a.sum(axis=1)
    p = a/d[:,None]
    pi = d/d.sum()
    states = list(product((0,1),repeat=n))
    lookup = {s:i for i,s in enumerate(states)}
    generator = np.zeros((len(states),len(states)))
    discordances = np.zeros(len(states))
    for i,s in enumerate(states):
        discordances[i] = sum(a[x][y]*(s[x] != s[y])
                              for x in range(n) for y in range(n))/a.sum()
        for x in range(n):
            flipped = list(s)
            flipped[x] = 1-s[x]
            rate = sum(p[x][y] for y in range(n) if s[x] != s[y])
            generator[i,lookup[tuple(flipped)]] += rate
            generator[i,i] -= rate
    q = p-np.eye(n)
    pair = np.kron(q,np.eye(n))+np.kron(np.eye(n),q)
    idx = np.flatnonzero((1-np.eye(n)).astype(bool).ravel())
    killed = pair[np.ix_(idx,idx)]
    nue = (a/a.sum()).ravel()
    tol = 2e-10
    max_dual_error = 0.
    max_variance = 0.
    for t in [0,0.01,0.1,0.5,1,4]:
        moments = uniformized_action(generator,np.column_stack([discordances,discordances**2]),t,n)
        var = moments[:,1]-moments[:,0]**2
        bound = 4*(1+2*t)*(pi@pi)
        assert var.min() >= -tol and var.max() <= bound+tol
        survival = nue[idx]@uniformized_action(killed,np.ones(len(idx)),t,2)
        for u in [0,1/7,1/2,6/7,1]:
            weights = np.array([u**sum(s)*(1-u)**(n-sum(s)) for s in states])
            mean = weights@moments[:,0]
            product_var = weights@moments[:,1]-mean**2
            assert -tol <= product_var <= bound+tol
            error = abs(mean-2*u*(1-u)*survival)
            assert error < tol
            max_dual_error = max(max_dual_error,error)
            max_variance = max(max_variance,product_var,float(var.max()))
    return {"n":n,"states":len(states),"max_dual_error":float(max_dual_error),
            "max_observed_variance":float(max_variance)}


def main():
    mixed = tree_derivatives({3:F(3,8),5:F(5,8)})
    regular = tree_derivatives({4:F(1)})
    assert mixed["derivatives"] == ["1","-1/2","1","-569/240"]
    assert regular["derivatives"] == ["1","-1/2","1","-19/8"]
    diff = F(mixed["derivatives"][3])-F(regular["derivatives"][3])
    assert diff == F(1,240)
    witness_a = graph_from_edges(5,[e for e in combinations(range(5),2) if e != (0,1)])
    ds = list(map(sum,witness_a))
    state = [1,0,0,0,0]
    bracket = sum((F(witness_a[x][y],ds[x])*F(ds[x],sum(ds))**2
                   *(state[x]-state[y])**2 for x in range(5) for y in range(5)),F(0))
    discordance = F(sum(witness_a[x][y]*(state[x] != state[y])
                         for x in range(5) for y in range(5)),sum(ds))
    assert bracket == F(7,108) and discordance/5 == F(1,15)
    count_graphs, count_states = 0, 0
    for n in range(2,6):
        edges = list(combinations(range(n),2))
        for bits in product((0,1),repeat=len(edges)):
            a = graph_from_edges(n,[e for e,bit in zip(edges,bits) if bit])
            if min(map(sum,a)) == 0:
                continue
            count_states += exact_voter_check(a)
            count_graphs += 1
    loop_a = graph_from_edges(3,[(0,0),(0,1),(0,1),(1,2),(2,2)])
    count_states += exact_voter_check(loop_a)
    count_graphs += 1
    dense = graph_from_edges(8,[e for e in combinations(range(8),2) if e not in [(0,1),(0,2),(3,4)]])
    loopy_dense = [row[:] for row in dense]
    loopy_dense[0][0] += 2
    loopy_dense[1][2] += 1
    loopy_dense[2][1] += 1
    spectra = [spectral_check(a) for a in [witness_a,dense,loopy_dense]]
    dynamics = [dynamic_check(a) for a in [witness_a,loop_a,
                graph_from_edges(4,[(0,1),(2,3)])]]
    result = {"passed":True,"mixed_tree":mixed,"regular_tree":regular,
              "third_derivative_difference":str(diff),
              "bracket_witness":{"degrees":ds,"bracket":str(bracket),
                                 "D_over_n":str(discordance/5)},
              "exact_graphs":count_graphs,"exact_states":count_states,
              "spectral_checks":spectra,"dynamic_checks":dynamics}
    target = Path(__file__).with_name("referee_checks.json")
    target.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
