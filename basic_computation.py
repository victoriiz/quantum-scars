import numpy as np
psi = np.array([1/np.sqrt(2), 1/np.sqrt(2)])  # pure state
rho = np.outer(psi, psi.conj())               # density matrix, the outer product
print(rho)

#partial trace for 2 qubit system below
def partial_trace(rho, dim_A, dim_B):
    rho_A = np.zeros((dim_A, dim_A), dtype=complex)
    for i in range(dim_A):
        for j in range(dim_A):
            rho_A[i, j] = sum(rho[i*dim_B + k, j*dim_B + k] for k in range(dim_B))
    return rho_A

rho_AB = np.array([[0.25, 0, 0, 0.25],
                   [0, 0.25, 0.25, 0],
                   [0, 0.25, 0.25, 0],
                   [0.25, 0, 0, 0.25]])
rho_A = partial_trace(rho_AB, dim_A=2, dim_B=2)
print(rho_A)

