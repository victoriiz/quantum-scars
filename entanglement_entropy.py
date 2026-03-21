import numpy as np
from numpy.linalg import eigvals

c1 = np.random.normal(0, 1) + 1j*np.random.normal(0, 1)
c2 = np.random.normal(0, 1) + 1j*np.random.normal(0, 1)
c3 = np.random.normal(0, 1) + 1j*np.random.normal(0, 1)
c4 = np.random.normal(0, 1) + 1j*np.random.normal(0, 1)

#normalize
psi = np.array([c1, c2, c3, c4])
psi/=np.linalg.norm(psi) #check norm documentation

C = psi.reshape(2,2) #ensure correct command to actually make C
#print(C)

rho_A_C = C @ C.conj().T

# reduced density matrix rho_A
rho_full = np.outer(psi, psi.conj())
rho_A = np.zeros((2, 2), dtype=complex)
rho_A[0, 0] = rho_full[0, 0] + rho_full[1, 1]
rho_A[0, 1] = rho_full[0, 2] + rho_full[1, 3]
rho_A[1, 0] = rho_full[2, 0] + rho_full[3, 1]
rho_A[1, 1] = rho_full[2, 2] + rho_full[3, 3]

eigenvals = eigvals(rho_A)
eigenvals = np.abs(eigenvals)
entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
entropy_base2 = entropy_ln/np.log(2)

def format_complex_number(z, prec=2):
    real = f"{z.real:.{prec}f}"
    imag = f"{abs(z.imag):.{prec}f}"
    if z.imag >= 0:
        return f"{real} + {imag}i"
    else:
        return f"{real} - {imag}i"

def pretty_print(psi, prec=2):
    basis_states = ["|00⟩", "|01⟩", "|10⟩", "|11⟩"]
    formatted_terms = [f"{format_complex_number(psi[i], prec)} {basis_states[i]}" for i in range(len(psi))]
    non_zero_terms = [term for term in formatted_terms if not term.startswith("0.00 + 0.00i")]
    return " + ".join(non_zero_terms)

page_entropy = np.log(4) - 4/(2*4)

print(f"Quantum State |ψ⟩: {pretty_print(psi)}")

print(f"Entanglement Entropy (ln): {entropy_ln}")
print(f"Entanglement Entropy (base 2): {entropy_base2}")
print(f"\nDifference between numerical and approximation: {abs(entropy_ln - page_entropy)}")
print(rho_A-rho_A_C)
print(np.linalg.norm(rho_A-rho_A_C))

#create system based on paper with n_A, n_B qubits, with n_A+n_B qubits for system total
#calculate entropy of A
#check if consistent with paper


print("successful!!!")
