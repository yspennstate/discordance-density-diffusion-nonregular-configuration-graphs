#!/usr/bin/env python3
"""Separate exact-arithmetic audit. Does not import explore.py.
Enumerates local trees and applies the killed generator, rather than coding
the derivative formula. Checks finite voter drift and bracket by enumeration.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json


def tree_operator_derivative(q):
    total=F(0); cases=0
    for a,b in product(q,repeat=2):
        for assignment in product(q,repeat=a+b-2):
            neighbors=[[1],[0]]
            for root,cs in [(0,assignment[:a-1]),(1,assignment[a-1:])]:
                for degree in cs:
                    v=len(neighbors); neighbors.append([root]); neighbors[root].append(v)
                    for _ in range(degree-1):
                        leaf=len(neighbors); neighbors.append([v]); neighbors[v].append(leaf)
            @lru_cache(None)
            def apply(k,x,y):
                if x==y: return F(0)
                if k==0: return F(1)
                out=-2*apply(k-1,x,y)
                out+=sum((apply(k-1,z,y) for z in neighbors[x]),F(0))/len(neighbors[x])
                out+=sum((apply(k-1,x,z) for z in neighbors[y]),F(0))/len(neighbors[y])
                return out
            weight=q[a]*q[b]
            for c in assignment: weight*=q[c]
            total+=weight*apply(3,0,1); cases+=1
    return {'third_derivative':str(total),'degree_assignments':cases}


def exact_voter_counterexample():
    n=5
    neighbors=[[y for y in range(n) if y!=x and {x,y}!={0,1}] for x in range(n)]
    d=list(map(len,neighbors)); L=sum(d); pi=[F(x,L) for x in d]
    checked=0; witness=None
    for state in range(1<<n):
        eta=[(state>>x)&1 for x in range(n)]
        z=sum((pi[x]*eta[x] for x in range(n)),F(0))
        drift=F(0); quad=F(0); independent_bracket=F(0); D=F(0)
        for x in range(n):
            for y in neighbors[x]:
                dz=pi[x]*(eta[y]-eta[x])
                drift+=dz/d[x]
                quad+=((z+dz)**2-z**2)/d[x]
                independent_bracket+=F(d[x],L*L)*(eta[x]!=eta[y])
                D+=F(1,L)*(eta[x]!=eta[y])
        assert drift==0
        assert quad==independent_bracket
        if witness is None and quad!=D/n:
            witness={'state':state,'opinions':eta,'bracket':str(quad),'D_over_n':str(D/n)}
        checked+=1
    assert witness is not None
    return {'states_checked':checked,'nonregular_witness':witness}


def main():
    mixed=tree_operator_derivative({3:F(3,8),5:F(5,8)})
    regular=tree_operator_derivative({4:F(1)})
    assert mixed['third_derivative']=='-569/240'
    assert regular['third_derivative']=='-19/8'
    out={'status':'all exact assertions passed','independent_of':'explore.py',
         'external_review':False,'mixed35_tree_operator':mixed,
         'regular4_tree_operator':regular,'finite_voter':exact_voter_counterexample()}
    Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
