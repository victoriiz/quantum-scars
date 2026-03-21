#to run: C:\Users\15840\AppData\Local\Programs\Python\Python310\python.exe "c:/Users/15840/OneDrive/Documents/quantum/senior research 24-25/scar_compute_revised2.py"
import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt

sigma_x = np.array([[0, 1], [1, 0]])
sigma_z = np.array([[1, 0], [0, -1]])

L = 6

def is_allowed(state):
    binary = format(state, f'0{L}b')
    if '11' in binary: return False
    if binary[-1] == '1' and binary[0] == '1': return False
    return True

allowed_states = [i for i in range(2**L) if is_allowed(i)]
dim = len(allowed_states)
print(f"Constrained Hilbert space dimension: {dim}")

def get_trans_orbits(states):
    orbits = {}
    periods = {}
    visited = set()
    
    for state in states:
        if state in visited: continue
        binary = format(state, f'0{L}b')
        orbit = []
        current = state
        for p in range(1, L+1):
            orbit.append(current)
            current = int(binary[p:] + binary[:p], 2) 
            if current == state: 
                periods[state] = p
                break
        root = min(orbit)
        orbits[root] = orbit
        visited.update(orbit)
        
    return orbits, periods

orbits, periods = get_trans_orbits(allowed_states)
print(f"Found {len(orbits)} translation orbits")
print("All orbits:", {k: [format(s, f'0{L}b') for s in orbits[k]] for k in list(orbits.keys())})

k0_basis = []
for root in orbits:
    p = periods[root]
    norm_factor = np.sqrt(p)/L
    k0_basis.append((root, norm_factor))  
    
#print(f"periods: {periods}")
print(f"basis: {k0_basis}")
dim_k0 = len(k0_basis)
print(f"k=0 sector dimension: {dim_k0} (reduction by factor of ~{L})")

#creates dict mapping to rep_idx
def create_rep_dict():
    rep_dict = {}
    idx=0
    for basis in orbits:
        for state in orbits[basis]:
            rep_dict[state] = idx
        idx += 1
    return rep_dict

print(f"Representative dict: {create_rep_dict()}")

def construct_hamiltonian(L, basis_states, orbits, periods):
    dim = len(basis_states)
    H = np.zeros((dim, dim))
    
    reverse_dict_rep_idx = {}   # idx -> list of states
    dict_rep_idx = {}  #state -> idx
    for idx, (root, _) in enumerate(basis_states):
        for state in orbits[root]:
            dict_rep_idx[state] = idx
            if idx not in reverse_dict_rep_idx:
                reverse_dict_rep_idx[idx] = [state]
            else:
                reverse_dict_rep_idx[idx].append(state)
    print(f"Reverse Rrpresentative dict: {reverse_dict_rep_idx}")

    for i, (root_i, norm_i) in enumerate(basis_states):
        rep_m = np.zeros(dim)

        orbit_i = orbits[root_i]

        for state in orbit_i:
            for site in range(L):
                s_j = state ^ (1 << site)  
                left_ok = (site == 0) or not (state & (1 << (site-1)))
                right_ok = (site == L-1) or not (state & (1 << (site+1)))
                    
                if left_ok and right_ok:
                    rep_j_idx = dict_rep_idx.get(s_j)
                    if rep_j_idx is not None:
                        rep_m[rep_j_idx] += 1
                        
        for j in np.nonzero(rep_m)[0]:
            #_, norm_j = basis_states[j]
            p_i = len(orbit_i)
            p_j = len(reverse_dict_rep_idx[j])
            #H[j, i] = rep_m[j] * norm_i * norm_j
            H[j, i] = rep_m[j]*(p_i/p_j)
            #H[j, i] = rep_m[j]*(norm_j)

    return H

def construct_hamiltonian1(L, basis_states, orbits, periods):
    dim = len(basis_states)
    H = np.zeros((dim, dim))
    
    # Create dictionary mapping states to their representative indices
    dict_rep_idx = {}
    for idx, (root, _) in enumerate(basis_states):
        for state in orbits[root]:
            dict_rep_idx[state] = idx
    
    # Precompute weights for converting bits to integer (matches MATLAB's 2.^(N-1:-1:0))
    weights = 2**np.arange(L-1, -1, -1)
    
    # Periodic boundary neighbors (matches MATLAB's im = [N, 1:N-1] and ip = [2:N, 1])
    im = np.roll(np.arange(L), 1)   # left neighbors [L-1, 0, 1, 2, ..., L-2]
    ip = np.roll(np.arange(L), -1)  # right neighbors [1, 2, ..., L-1, 0]
    
    for rep_i_idx, (root_i, norm_i) in enumerate(basis_states):
        p_i = periods[root_i]
        rep_m = np.zeros(dim)
        
        for state_i in orbits[root_i]:
            # Convert state to bit array (matches MATLAB's bitget)
            b = np.array([(state_i >> k) & 1 for k in range(L-1, -1, -1)])
            
            for site in range(L):
                if b[im[site]] == 0 and b[ip[site]] == 0:  # PXP constraint
                    b_flip = b.copy()
                    b_flip[site] = 1 - b_flip[site]  # flip the bit
                    s_j = np.sum(b_flip * weights)  # convert back to integer state
                    
                    if s_j in dict_rep_idx:
                        rep_j_idx = dict_rep_idx[s_j]
                        rep_m[rep_j_idx] += 1
        
        # Fill Hamiltonian with proper normalization
        for rep_j_idx in np.nonzero(rep_m)[0]:
            root_j, norm_j = basis_states[rep_j_idx]
            p_j = periods[root_j]
            H[rep_i_idx, rep_j_idx] = rep_m[rep_j_idx] * norm_i * norm_j * np.sqrt(p_i/p_j)
    
    return H


'''
to construct H (Dr. Zhou's notes):
loop over only one index, label all indicies where it's connected over X, given by normalization constant

'''
H_trans = construct_hamiltonian(L, k0_basis, orbits, periods)
eigenvals, eigenstates = eigh(H_trans) 
eigenstates = eigenstates.T  

def create_z2_state(L):
    z2_state = sum(1 << i for i in range(0, L, 2))
    return z2_state if z2_state in allowed_states else None

z2_state = create_z2_state(L)
print(f"\nZ2 state: {format(z2_state, f'0{L}b') if z2_state else 'Not allowed'}")

def compute_z2_overlaps(eigenstates, orbits, basis_states):
    overlaps = []
    z2_coeff = None
    for i, (root, norm) in enumerate(basis_states):
        if z2_state in orbits[root]:
            z2_coeff = norm
            z2_idx = i
            break
    
    if z2_coeff is None:
        return None, None
    
    overlaps = [np.abs(psi[z2_idx] * z2_coeff)**2 for psi in eigenstates]
    return overlaps, z2_idx

overlaps, z2_idx = compute_z2_overlaps(eigenstates, orbits, k0_basis)

def pad_state(psi, basis_states):
    full_state = np.zeros(2**L, dtype=complex)
    for i, (root, norm) in enumerate(basis_states):
        for state in orbits[root]:
            full_state[state] += psi[i]*norm
    return full_state

def gen_rho_A(psi, m, n):
    C = psi.reshape(m, n)
    rho_A = C @ C.conj().T
    return rho_A

#tr(rho_A^2)
def compute_S2(rho_A):
    tr_rho2 = np.sum(np.abs(rho_A)**2)   #matlab sumel?
    #check if element-wise and if ALL elements are summed
    return -np.log(tr_rho2)

half_L = L // 2
m = 2**half_L
n = 2**(L - half_L)
S2_entropies = []

for psi in eigenstates:
    full_state = pad_state(psi, k0_basis)
    rho_A = gen_rho_A(full_state,m,n)
    S2_entropies.append(compute_S2(rho_A))

print(f"Eigenvalues: {eigenvals}")         

 #L = 6: [-2.22601737e+00 -2.11770370e-01  1.30951281e-17  2.11770370e-01 2.22601737e+00]

 # full L = 6: [-3.63027662e+00 -2.64575131e+00 -1.73205081e+00 -1.73205081e+00
 #-1.34947829e+00 -1.00000000e+00 -1.00000000e+00 -5.96629389e-16
 #-3.99377568e-16  1.13101252e-15  1.61056335e-15  1.00000000e+00
 # 1.00000000e+00  1.34947829e+00  1.73205081e+00  1.73205081e+00
 # 2.64575131e+00  3.63027662e+00]
 
########## PLOTS ################
plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.scatter(eigenvals, S2_entropies, s=10, c='b', label='Eigenstates')
if z2_state is not None and overlaps is not None:
    threshold = 0.01
    high_overlap = np.array(overlaps) > threshold
    plt.scatter(eigenvals[high_overlap], np.array(S2_entropies)[high_overlap],
                s=50, c='r', marker='*', label='Scar states')
plt.xlabel('Energy')
plt.ylabel('S2 entanglement entropy')
plt.title('Entanglement spectrum (k=0 sector)')
plt.legend()
plt.grid(True)

if z2_state is not None and overlaps is not None:
    plt.subplot(122)
    plt.yscale('log')
    plt.ylim([1e-10, 1])
    plt.scatter(eigenvals, overlaps, s=10)
    plt.scatter(eigenvals[high_overlap], np.array(overlaps)[high_overlap],
                s=30, c='r', marker='*')
    plt.xlabel('Energy')
    plt.ylabel('Overlap with |Z2>')
    plt.title('Scar state identification')
    plt.grid(True)

plt.tight_layout()
plt.show()

if z2_state is not None and overlaps is not None:
    scar_indices = np.where(np.array(overlaps) > threshold)[0]
    print(f"\nFound {len(scar_indices)} scar states:")
    print("Energies:", eigenvals[scar_indices])
    print("S2 entropies:", np.array(S2_entropies)[scar_indices])
    print("Overlaps:", np.array(overlaps)[scar_indices])