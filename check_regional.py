"""Check the perturbation bounds against dense spectra on small weighted graphs."""
import numpy as np
from scipy import linalg, sparse

from regional_undercount import bounds_from_action, ClusterOperator, BUDGETS
from sparse_modes import Laplacian


def main():
    rng=np.random.default_rng(16470)
    for trial in range(24):
        n=8
        # A weighted ring yields a separated second nonzero spectrum in most
        # draws. The heterogeneous dense contribution prevents repeated modes.
        w=rng.uniform(0.1,3,size=(n,n))
        w=np.triu(w,1)
        w=w+w.T
        for k in range(n-1):
            w[k,k+1]+=10
            w[k+1,k]+=10
        w[0,n-1]+=4
        w[n-1,0]+=4
        w*=50_000
        l=np.diag(w.sum(axis=1))-w
        eigen,vecs=linalg.eigh(l)
        lam,lam3=eigen[1:3]
        v=vecs[:,1]
        assert abs(v.sum())<1e-10
        cover=np.triu(rng.uniform(0.4,1,size=(n,n)),1)
        edits=w*(cover+cover.T)
        s=np.diag(edits.sum(axis=1))-edits
        # Match the integer-like budget convention without rounding support mass.
        actual_mass=float(edits.sum()/2)
        e=l@v-lam*v
        rows=bounds_from_action(s@v,actual_mass,v,lam,lam3,e,"test",str(trial))
        op=Laplacian(sparse.csr_matrix(w))
        for row in rows:
            rho=row["attenuation"]
            new=l-rho*s
            tested=ClusterOperator(op,sparse.csr_matrix(edits),rho)
            assert np.allclose(tested.apply(v),new@v,atol=2e-8,rtol=1e-12)
            direct=1-linalg.eigvalsh(new,subset_by_index=[1,1])[0]/lam
            assert row["lower"]-1e-10<=direct<=row["upper"]+1e-10
    print(f"Verified the regional operator and both perturbation limits in {24*len(BUDGETS)} dense controls.")


if __name__=="__main__":
    main()
