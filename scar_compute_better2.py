import numpy as np
from numpy.linalg import eigvals, eigh
import matplotlib.pyplot as plt

# Pauli matrices
sigma_x = np.array([[0, 1], [1, 0]])
sigma_z = np.array([[1, 0], [0, -1]])

L = 16

def is_allowed(state):
    binary = format(state, f'0{L}b')
    if '11' in binary: return False
    if binary[-1]=='1' and binary[0]=='1': return False
    return True

allowed_states = [i for i in range(2**L) if is_allowed(i)]
dim = len(allowed_states)
print(f"Constrained Hilbert space dimension: {dim}")

state_to_idx = {s: i for i, s in enumerate(allowed_states)}

def construct_pxp_hamiltonian(L, allowed_states):
    H = np.zeros((dim, dim))
    
    for i, state in enumerate(allowed_states):
        for site in range(L):
            new_state = state^(1 << site) 
            
            if new_state in state_to_idx: 
                left_ok = (site == 0) or not (state & (1 << (site-1)))
                right_ok = (site == L-1) or not (state & (1 << (site+1)))
                
                if left_ok and right_ok:
                    j = state_to_idx[new_state]
                    H[i, j] += 1.0
    return H

H_pxp = construct_pxp_hamiltonian(L, allowed_states)
eigenvals, eigenstates = eigh(H_pxp)
eigenstates = eigenstates.T  

###### NEW FUNCTIONS FOR ATTEMPTING INVARIANCE SYMMETRY BELOW ########

def get_trans_basis(allowed_states):
    orbits = {}
    for state in allowed_states:
        binary = format(state, f'0{L}b')
        orbit = []
        for shift in range(L):
            translated = binary[shift:] + binary[:shift]
            orbit.append(int(translated, 2))
        root = min(orbit)
        if root not in orbits:
            orbits[root] = orbit
    return orbits

orbits = get_trans_basis(allowed_states)
print(orbits)
invariant_states = list(orbits.keys())  
dim_invariant = len(invariant_states)

def construct_hamiltonian2(L, invariant_states, orbits):
    H = np.zeros((dim_invariant, dim_invariant))
    for i, root_i in enumerate(invariant_states):
        orbit_i = orbits[root_i]
        N_i = len(orbit_i)
        for j, root_j in enumerate(invariant_states):
            orbit_j = orbits[root_j]
            N_j = len(orbit_j)
            H_ij = 0
            for state_i in orbit_i:
                for state_j in orbit_j:
                    for site in range(L):
                        new_state = state_j ^ (1 << site)
                        if new_state == state_i:
                            left_ok = (site == 0) or not (state_j & (1 << (site-1)))
                            right_ok = (site == L-1) or not (state_j & (1 << (site+1)))
                            if left_ok and right_ok:
                                H_ij += 1.0
            H[i, j] = H_ij/np.sqrt(N_i * N_j)  
    return H

H_invariant = construct_hamiltonian2(L, invariant_states, orbits)
#eigenvals, eigenstates = eigh(H_invariant)
#eigenstates = eigenstates.T  

def get_ref_basis(orbits):
    parity_even = []
    parity_odd = []
    for root, orbit in orbits.items():
        reflected = int(format(root, f'0{L}b')[::-1], 2)
        if reflected in orbit:
            if root == reflected:
                parity_even.append(root)  
            else:
                parity_odd.append(root)   
        else:
            parity_even.append(root)
    return parity_even, parity_odd

parity_even, parity_odd = get_ref_basis(orbits)
print(parity_even)
print(parity_odd)
#################################
def create_z2_state(L):
    z2_state = sum(1 << i for i in range(0, L, 2))
    return z2_state if z2_state in state_to_idx else None

def create_z2_invariant(z2_state, orbits, invariant_states):
    z2_invariant = np.zeros(len(invariant_states))
    for i, root in enumerate(invariant_states):
        if z2_state in orbits[root]:
            z2_invariant[i] = 1.0 / np.sqrt(len(orbits[root]))  # Normalized
            break
    return z2_invariant

z2_state = create_z2_state(L)
z2_vector = np.zeros(dim)

if z2_state is not None:
    z2_vector[state_to_idx[z2_state]] = 1.0
    print("Successfully created |Z2> state")

def gen_rho_A(psi, m, n):
    C = psi.reshape(m, n)
    rho_A = C @ C.conj().T
    return rho_A

def calc_entropy(rho_A):
    evals = eigvals(rho_A)
    evals = evals[evals > 1e-10]  
    entropy_ln = -np.sum(evals * np.log(evals))
    entropy_base2 = entropy_ln / np.log(2)
    return (entropy_ln, entropy_base2)

def pad_state(psi_constrained, allowed_states):
    psi_full = np.zeros(2**L, dtype=complex)
    for i, s in enumerate(allowed_states):
        psi_full[s] = psi_constrained[i]
    return psi_full

def pad_invariant_state(psi_invariant, orbits, full_dim=2**L):
    psi_full = np.zeros(full_dim, dtype=complex)
    for i, root in enumerate(orbits.keys()):
        for state in orbits[root]:
            psi_full[state] += psi_invariant[i] / np.sqrt(len(orbits[root]))
    return psi_full

half_L = L // 2
m = 2**half_L
n = 2**(L - half_L)
entropies = []
overlaps = []

for i in range(len(eigenvals)):
    full_state = pad_invariant_state(eigenstates[i], orbits)
    
    rho_A = gen_rho_A(full_state, m, n)
    entropy = calc_entropy(rho_A)
    entropies.append(entropy[0])  
    if z2_state is not None:
        overlaps.append(np.abs(np.dot(eigenstates[i].conj(), z2_vector))**2)

plt.figure(figsize=(12, 5))
plt.subplot(121)
plt.scatter(eigenvals, entropies, s=10, c='b', label='Eigenstates')
if z2_state is not None:
    high_overlap = np.array(overlaps) > 0.01  #NOTE: CHANGE THRESHOLD HERE??
    plt.scatter(eigenvals[high_overlap], np.array(entropies)[high_overlap],
                s=30, c='r', label='Scar states')
plt.xlabel('Energy')
plt.ylabel('Half-system entanglement entropy (ln)')
plt.title('Entanglement spectrum')
plt.legend()
plt.grid(True)
    
if z2_state is not None:
    plt.subplot(122)
    plt.yscale('log')
    plt.ylim([10e-10,1])
    plt.scatter(eigenvals, overlaps, s=10)
    plt.xlabel('Energy')
    plt.ylabel('Overlap with |Z2> state')
    plt.title('Scar state identification')
    plt.grid(True)

plt.tight_layout()
plt.show()

if z2_state is not None:
    scar_indices = np.where(np.array(overlaps) > 0.1)[0]
    print(f"\nFound {len(scar_indices)} scar states with significant |Z2> overlap:")
    print("Energies:", eigenvals[scar_indices])
    print("Entropies:", np.array(entropies)[scar_indices])
    print("Overlaps:", np.array(overlaps)[scar_indices])