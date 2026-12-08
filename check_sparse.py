"""Verify the sparse operator, the Ritz bounds and the leaf upper bound on known graphs."""
import numpy as np
from scipy import linalg, sparse

from flywire_experiment import bounds
from sparse_modes import Laplacian, multigrid, solve


def main():
    rng = np.random.default_rng(8149)
    n = 72
    A = np.zeros((n, n))
    for i in range(1, n - 6):
        w = rng.uniform(0.7, 9.0, size=i) * (rng.random(i) < .15)
        w[i - 1] = 4.0
        A[i, :i] = A[:i, i] = w
    for i in range(n - 6, n):
        j = i - (n - 6)
        A[i, j] = A[j, i] = float(j + 1)
    d = A.sum(axis=1)
    lap = np.diag(d) - A
    values, modes = linalg.eigh(lap)
    lam, v = values[1], modes[:, 1]
    csr = sparse.csr_matrix(A)
    op = Laplacian(csr)
    op.preconditioner = multigrid(csr, d)
    sparse_base = solve(op, block=3, want=2, seed=2709)
    assert np.allclose(sparse_base["values"], values[1:3], rtol=0, atol=1e-10)
    assert max(sparse_base["residuals"]) < 1e-8

    for tau in (.10, .45, .90, .97):
        budget = tau * d.min()
        b = bounds(csr, d, v, lam, budget)
        for i in range(n):
            new = A.copy()
            factor = 1 - budget / d[i]
            new[i, :] *= factor
            new[:, i] *= factor
            actual = np.diag(new.sum(axis=1)) - new
            lp = Laplacian(csr, d, vertex=i, attenuation=budget / d[i])
            assert np.allclose(lp.apply(v), actual @ v, atol=1e-12)
            exact = linalg.eigvalsh(actual, subset_by_index=[1, 1])[0]
            loss = 1 - exact / lam
            assert b["Bcombined"][i] - 1e-10 <= loss <= b["upper"][i] + 1e-10
            if i in (0, n - 6, n - 1):
                lp.preconditioner = op.preconditioner
                ans = solve(lp, block=1, want=1, seed=3009, warm=v[:, None])
                assert abs(ans["values"][0] - exact) < 1e-9
                assert ans["residuals"][0] < 1e-8
        unif = linalg.eigvalsh(lap * (1 - 2 * budget / d.sum()), subset_by_index=[1, 1])[0]
        assert abs(1 - unif / lam - 2 * budget / d.sum()) < 1e-11
    print("Validated the sparse solver and analytical bounds for 288 fixed-weight star perturbations.")


if __name__ == "__main__":
    main()
