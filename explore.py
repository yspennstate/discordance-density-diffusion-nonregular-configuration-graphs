#!/usr/bin/env python3
"""Reproducible numerical audit for the nonregular configuration-graph voter paper.
No simulation is used as a proof.
Run: python3 explore.py --output checks.json
"""
import argparse, json, math
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, eye, kron, diags
from scipy.sparse.linalg import eigsh, expm_multiply, spsolve

TOL=2e-9

def dot(a,b):
    """Explicit contraction avoids a macOS Accelerate matmul warning bug."""
    if a.ndim==1 and b.ndim==1: return np.einsum("i,i->",a,b)
    if a.ndim==2 and b.ndim==1: return np.einsum("ij,j->i",a,b)
    if a.ndim==1 and b.ndim==2: return np.einsum("i,ij->j",a,b)
    raise ValueError("unsupported contraction")

def check(ok, msg):
    if not ok: raise AssertionError(msg)

def config(degrees, rng):
    stubs=np.repeat(np.arange(len(degrees)), degrees)
    rng.shuffle(stubs)
    a=np.zeros((len(degrees),len(degrees)))
    for x,y in stubs.reshape(-1,2):
        a[x,y]+=1; a[y,x]+=1
    return a

def pair_data(a):
    n=len(a); d=a.sum(1); L=d.sum(); pi=d/L
    p=csr_matrix(a/d[:,None]); q=p-eye(n)
    big=kron(q,eye(n))+kron(eye(n),q)
    mask=np.array([x*n+y for x in range(n) for y in range(n) if x!=y])
    k=big.tocsr()[mask][:,mask]
    mu=np.outer(pi,pi).ravel()[mask]
    nu=(a/L).ravel()[mask]
    nusq=(d[:,None]*a/L**2).ravel()[mask]
    sym=-diags(np.sqrt(mu))@k@diags(1/np.sqrt(mu))
    vals, vec=eigsh(sym,k=2,which='SA',tol=1e-10)
    order=np.argsort(vals); vals=vals[order]; vec=vec[:,order]
    phi=vec[:,0]/np.sqrt(mu); phi/=dot(mu,phi)
    lam=vals[0]
    gap=eigh(np.eye(n)-a/np.sqrt(np.outer(d,d)),eigvals_only=True)[1]
    s2=dot(pi,pi); V=dot(mu,phi*phi)-1
    flux=2*dot(nusq,phi)
    ray=2*s2/(1-s2)
    check(abs(lam-flux)<TOL,'principal flux identity')
    check(lam<=ray+TOL,'Rayleigh upper bound')
    check(vals[1]>=gap-TOL,'Dirichlet eigenvalue interlacing')
    if lam<gap:
        check(V<=lam/(gap-lam)+TOL,'Poincare eigenfunction bound')
    c=1/(dot(mu,phi*phi)); rem=np.ones(len(mask))-c*phi
    check(abs(dot(mu,rem*phi))<TOL,'orthogonal remainder')
    check(dot(mu,rem*rem)<=V+TOL,'remainder norm')
    m=float(dot(mu,spsolve(-k,np.ones(len(mask)))))
    check(abs(m-c/lam)<=max(V,0)/gap+TOL,'mean meeting time remainder')
    errors=[]
    for t in [0,.01,.2,1,4,n]:
        surv=expm_multiply(k*t,np.ones(len(mask)))
        err=abs(dot(nu,surv)-c*(dot(nu,phi))*np.exp(-lam*t))
        bound=np.sqrt(np.sum(nu*nu/mu))*np.sqrt(dot(mu,rem*rem))*np.exp(-gap*t)
        check(err<=bound+TOL,'spectral survival remainder')
        errors.append(float(err))
        # Independently check the local-to-eigenfunction smoothing inequality.
        for start in [nu, nusq/s2]:
            survival=dot(start,surv)
            matcherr=abs(np.exp(-lam*t)*dot(start,phi)-survival)
            centerednorm=np.sqrt(np.sum((start-mu)**2/mu)+s2)
            # Full starting law may have diagonal mass; recover it below.
            if start is nu:
                fulldens=(a/L)/np.outer(pi,pi)
            else:
                fullstart=d[:,None]*a/(L*L*s2)
                fulldens=fullstart/np.outer(pi,pi)
            centerednorm=np.sqrt(np.sum(np.outer(pi,pi)*(fulldens-1)**2))
            matchbound=(1+np.exp(-gap*t)*centerednorm)*np.sqrt(max(V,0))
            check(matcherr<=matchbound+TOL,'smoothed local-to-eigenfunction matching')
    return {'n':n,'mean_degree':float(L/n),'gap':float(gap),'lambda_n':float(n*lam),
            'edge_phi':float(dot(nu,phi)),'weighted_edge_phi':float(n*dot(nusq,phi)),
            'mean_meeting_over_n':m/n,'variance_phi':float(V),'max_survival_remainder':max(errors)}

def voter_exact(a):
    n=len(a); d=a.sum(1); L=d.sum(); pi=d/L; s2=dot(pi,pi)
    count=1<<n; bits=((np.arange(count)[:,None]>>np.arange(n))&1)
    discord=np.array([np.sum(a*(b[:,None]!=b[None,:]))/L for b in bits])
    dens=dot(bits,pi)
    gen=np.zeros((count,count))
    bformula=np.zeros(count)
    for state,b in enumerate(bits):
        for x in range(n):
            rate=np.sum(a[x]*(b!=b[x]))/d[x]
            nxt=state^(1<<x)
            gen[state,nxt]+=rate; gen[state,state]-=rate
        bformula[state]=np.sum(d[:,None]*a*(b[:,None]!=b[None,:]))/L**2
    check(np.max(abs(dot(gen,dens)))<TOL,'weighted martingale')
    check(np.max(abs(dot(gen,dens*dens)-bformula))<TOL,'exact bracket')
    # The unweighted bracket fails on this nonregular graph for some states.
    bad=float(np.max(abs(bformula-discord/n)))
    rows=[]
    for u in [0,.1,.5,.9,1]:
        init=np.prod(np.where(bits,u,1-u),axis=1)
        for t in [0,.001,.05,.3,1,3]:
            sem=expm_multiply(csr_matrix(gen*t),np.eye(count))
            law=dot(init,sem)
            mean=dot(law,discord); var=dot(law,discord**2)-mean**2
            worst=float(np.max(dot(sem,discord**2)-(dot(sem,discord))**2))
            bound=4*(1+2*t)*s2
            check(var<=bound+TOL and worst<=bound+TOL,'four-walk variance bound')
            # Independent two-walk method, not the voter generator.
            p=csr_matrix(a/d[:,None]); q=p-eye(n)
            big=(kron(q,eye(n))+kron(eye(n),q)).tocsr()
            mask=np.array([x*n+y for x in range(n) for y in range(n) if x!=y])
            k=big[mask][:,mask]
            nu=(a/L).ravel()[mask]
            dual=2*u*(1-u)*(dot(nu,expm_multiply(k*t,np.ones(len(mask)))))
            check(abs(mean-dual)<TOL,'exact voter / dual equality')
            if t==0 and np.max(np.diag(a))==0 and np.max(a)<=1:
                v=u*(1-u); M=L/2; prob=2*v
                explicit=(M*prob*(1-prob)+2*np.sum(d*(d-1)/2)*v*(1-4*v))/M**2
                check(abs(var-explicit)<TOL,'time-zero exact variance')
            rows.append({'u':u,'t':t,'variance':float(max(var,0)),
                         'worst_deterministic_variance':worst,'bound':bound})
    return {'n':n,'bracket_naive_max_error':bad,'checks':rows}

def derivative_audit():
    cases=[]
    for law in [{3:F(1)}, {4:F(1)}, {3:F(1,2),6:F(1,2)}, {3:F(1,2),5:F(1,2)}, {3:F(1,4),4:F(3,4)}]:
        m=sum(F(d)*p for d,p in law.items()); q={d:F(d)*p/m for d,p in law.items()}
        r=sum(p/F(d) for d,p in q.items()); s=sum(p/F(d*d) for d,p in q.items())
        # Direct enumeration of local endpoint and newly exposed neighbor degrees.
        deriv=F(0)
        for a,b,c in product(q,q,q):
            hazard=1/F(a)+1/F(b)
            bx=1/F(c*a)+2/F(c*b)+1/F(a*b)
            by=1/F(c*b)+2/F(c*a)+1/F(a*b)
            val=-4*hazard-F(a-1,a)*bx-F(b-1,b)*by
            deriv+=q[a]*q[b]*q[c]*val
        formula=-8*r-8*r*r+4*r*s+4*r**3
        check(deriv==formula,'third derivative rational enumeration')
        naive=-8*r-8*r*r+8*r**3
        check(deriv-naive==4*r*(s-r*r),'third derivative obstruction')
        cases.append({'p':{str(k):str(v) for k,v in law.items()},'mean':str(m),
                      'f_prime':str(-2*r),'f_second':str(4*r),'f_third':str(deriv),
                      'mean_degree_substitution_third':str(naive),'difference':str(deriv-naive)})
    # Gambler's ruin constants and radius truncation inequality on regular trees.
    for d in range(3,11):
        for R in [2,4,8,14]:
            hit=(1-1/(d-1))/(1-(d-1)**(-R))
            theta=(d-2)/(d-1)
            check(abs(hit*(1-(d-1)**(-R))-theta)<TOL,'regular radius bound equality')
    return cases

def tree_sample(samples,radius,seed):
    rng=np.random.default_rng(seed)
    # p(3)=p(6)=1/2; edge-root law q(3)=1/3,q(6)=2/3.
    def degree(): return 3 if rng.random()<1/3 else 6
    z=[]; w=[]; steps=[]; censored=0
    for _ in range(samples):
        ds=[degree(),degree()]; root_d=ds[0]
        parent=[-1,0]; depth=[0,1]
        nbr=[[1]+[-1]*(ds[0]-1),[0]+[-1]*(ds[1]-1)]
        x,y=0,1; jumps=0; hit=0
        while jumps<10000:
            move_x=rng.random()<.5; a=x if move_x else y
            j=int(rng.integers(ds[a])); b=nbr[a][j]
            if b<0:
                b=len(ds); db=degree(); ds.append(db); parent.append(a); depth.append(depth[a]+1)
                nbr.append([a]+[-1]*(db-1)); nbr[a][j]=b
            if move_x: x=b
            else: y=b
            jumps+=1
            if x==y: break
            a,b=x,y
            while depth[a]>depth[b]: a=parent[a]
            while depth[b]>depth[a]: b=parent[b]
            while a!=b: a,b=parent[a],parent[b]
            dist=depth[x]+depth[y]-2*depth[a]
            if dist>=radius: hit=1; break
        else: censored+=1
        z.append(hit); w.append(root_d/4.5*hit); steps.append(jumps)
    # Simultaneous confidence >= .99 via two Hoeffding bounds + union bound.
    margin=math.sqrt(math.log(400)/(2*samples))
    zbar=float(np.mean(z)); wbar=float(np.mean(w)); c=censored/samples
    lowfactor=1-2**(-radius); highfactor=1-5**(-radius)
    zi=[max(0,(zbar-margin)*lowfactor),min(1,(zbar+margin+c)*highfactor)]
    wi=[max(0,(wbar-(4/3)*margin)*lowfactor),min(4/3,(wbar+(4/3)*(margin+c))*highfactor)]
    check(zi[0]>=.5-.05 and zi[1]<=.8+.05,'theta min/max sanity')
    check(wi[0]>=5/9-.05 and wi[1]<=8/9+.05,'kappa min/max sanity')
    return {'law':'p(3)=p(6)=1/2','samples':samples,'radius':radius,'seed':seed,
            'radius_hit_mean':zbar,'weighted_radius_hit_mean':wbar,
            'theta_99pct_simultaneous_interval':zi,'kappa_99pct_simultaneous_interval':wi,
            'hoeffding_unit_margin':margin,'tree_error_factor':2**(-radius),
            'censored_paths':censored,'mean_jumps':float(np.mean(steps)),
            'interpretation':'Random confidence intervals, not deterministic certified constant enclosures.'}

def doublefac(k):
    ans=1
    while k>0: ans*=k; k-=2
    return ans

def combinatorial_audit():
    tested=0
    for L in range(6,82,2):
        for ell in range(1,L//2+1):
            probs=[]
            for b in range(ell+1):
                if (ell-b)%2 or (L-ell-b)%2: prob=F(0)
                else:
                    prob=F(math.comb(ell,b)*math.comb(L-ell,b)*math.factorial(b)
                           *doublefac(ell-b-1)*doublefac(L-ell-b-1),doublefac(L-1))
                probs.append(prob)
            check(sum(probs)==1,'exact boundary distribution normalization')
            eps=F(1,10); cutoff=int(eps*ell)
            actual=sum(probs[:cutoff+1]); j=math.ceil((1-eps)*ell/2)
            if 2*j>ell: check(actual==0,'boundary parity case')
            else:
                denom=math.prod(L-2*i-1 for i in range(j))
                union=F(math.comb(ell,2*j)*doublefac(2*j-1),denom)
                loose=2**ell*F(ell,L-ell)**j
                check(actual<=union<=loose,'small-set pairing upper bound')
            tested+=1
    for degrees in [[3,3],[3,3,4,4],[3,4,5,6],[3]*8,[6]*6]:
        L=sum(degrees); counts={}
        for subset in product([0,1],repeat=len(degrees)):
            ell=sum(d*b for d,b in zip(degrees,subset)); counts[ell]=counts.get(ell,0)+1
        for ell,num in counts.items():
            a=ell/L
            entropy=0 if a in (0,1) else -a*math.log(a)-(1-a)*math.log(1-a)
            check(math.log(num)<=L/3*entropy+TOL,'stub-volume set entropy bound')
    return {'exact_boundary_cases':tested,'entropy_degree_lists':5,
            'epsilon_tested':'1/10','L_even_range':[6,80]}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='checks.json'); ap.add_argument('--samples',type=int,default=40000)
    args=ap.parse_args(); rng=np.random.default_rng(20261201)
    # Small irregular simple graph, loops, parallel edges, and disconnected graph.
    a=np.ones((5,5))-np.eye(5); a[0,1]=a[1,0]=0
    b=np.array([[2.,2,0],[2,0,1],[0,1,2]])
    c=np.zeros((4,4)); c[0,1]=c[1,0]=c[2,3]=c[3,2]=1
    exact=[voter_exact(x) for x in [a,b,c]]
    graphs=[]
    for n in [16,32,64]:
        for label,degrees in [('regular3',[3]*n),('mixed36',[3]*(n//2)+[6]*(n//2))]:
            a=config(degrees,rng)
            # Connectedness is checked before spectral quantities are interpreted.
            from scipy.sparse.csgraph import connected_components
            if connected_components(csr_matrix(a))[0]!=1: continue
            row=pair_data(a); row['label']=label; graphs.append(row)
    out={'status':'all assertions passed','tolerance':TOL,'derivatives':derivative_audit(),
         'combinatorial':combinatorial_audit(),'exact_voter':exact,'killed_spectrum':graphs,'tree':tree_sample(args.samples,14,20261201)}
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'status':out['status'],'graphs':graphs,'tree':out['tree'],'derivatives':out['derivatives'],'combinatorial':out['combinatorial']},indent=2))

if __name__=='__main__': main()
