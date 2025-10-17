# network_coupling.py
# Compute coupling matrix J (bonded + nonbonded), Hermitian
# Apply minimum image convention to r_ij
# Display with top-left to bottom-right diagonal orientation

from groups import GroupAnalyzer
import numpy as np
import matplotlib.pyplot as plt
import sys
import numpy as np
from scipy.linalg import expm
from numpy.linalg import eigvalsh
import pandas as pd


# --- initialize analyzer ---
eq_file= sys.argv[1]
MACE_eq_file= sys.argv[2]
GA = GroupAnalyzer(eq_file, MACE_eq_file)

# --- simulation cell for minimum image convention ---
cell = GA.atoms.get_cell().array  # 3x3 cell matrix
inv_cell = np.linalg.inv(cell.T)

def minimum_image(rij):
    frac = np.dot(inv_cell, rij)
    frac -= np.round(frac)
    return np.dot(cell.T, frac)

# --- coupling definitions ---
def J_bonded(i, j):
    vi = GA.group_vec[i]
    vj = GA.group_vec[j]
    cos = np.abs(np.dot(vi, vj) / np.linalg.norm(vi) / np.linalg.norm(vj))
    ci = np.array([0.00, 1.275, 0.016, -0.870, -0.029, 0.540])
    ci /= np.sum(ci)
    return np.abs(np.sum(ci * cos ** np.arange(len(ci))))

def J_nonbonded(i, j):
    ci = GA.group_com[i][1]
    cj = GA.group_com[j][1]
    vi = GA.group_vec[i]
    vj = GA.group_vec[j]
    rij = minimum_image(cj - ci)
    r = np.linalg.norm(rij)
    if r < 1e-6:
        return 0.0
    rij /= r
    term = ((np.dot(vi, rij))**2) * ((np.dot(vj, rij))**2) * ((np.dot(vi, vj))**2)
    r0 = 3.5
    sigma = r0 / 0.75
    alpha = 1/sigma
    return 0.1*term * np.exp(-alpha * (r - r0))

# --- build Hermitian coupling matrix ---
numgroups = GA.get_group_count()
J = np.zeros((numgroups, numgroups), dtype=float)
J_bond = np.zeros((numgroups, numgroups), dtype=float)
J_nonbond = np.zeros((numgroups, numgroups), dtype=float)

for i in range(numgroups):
    for j in range(numgroups):
        if i > j:
            if GA.are_groups_bonded(i, j):
                J_bond[i,j] = J_bonded(i, j)
                J_bond[j,i] = J_bond[i,j]
            else:
                J_nonbond[i,j] = J_nonbonded(i, j)
                J_nonbond[j,i] = J_nonbond[i,j]

J = J_nonbond+J_bond

# --- visualize ---
plt.figure(figsize=(8, 8))
plt.imshow(J, cmap="plasma", interpolation="nearest", origin="upper")
plt.xlabel("Group index (j)")
plt.ylabel("Group index (i)")
cbar = plt.colorbar()
cbar.set_label("Coupling Strength (a.u.)")
plt.tight_layout()
plt.savefig("network.pdf")

# --- compute stats ---
bonded_vals = []
nonbonded_vals = []

def mean_strength(J_bond,J_nonbond):
    mask_bond = np.where(J_bond > 0)
    N_bond = len(J_bond[mask_bond])//2
    J_bond_mean = np.mean(J_bond[mask_bond])

    mask_nonbond = np.where(J_nonbond > 0)
    N_nonbond = len(J_nonbond[mask_nonbond])//2
    J_nonbond_mean = 2*(N_nonbond**(1/2))*np.mean(J_nonbond[mask_nonbond])

    return J_bond_mean, J_nonbond_mean

def algebraic_connectivity(J):
    D = np.diag(np.sum(J, axis=1))
    L = D - J
    eigvals = np.sort(eigvalsh(L))
    return eigvals[1]

def kirchhoff_index(J):
    D = np.diag(np.sum(J, axis=1))
    L = D - J
    eigvals = np.sort(eigvalsh(L))
    eigvals = eigvals[1:]
    return (numgroups*np.sum(1.0 / eigvals))/numgroups/numgroups

def estrada_index(J):
    return np.trace(expm(J))/len(J)

def entropy_of_weights(J):
    P = J / np.sum(J)
    P = P[P > 0]
    return -np.sum(P * np.log(P))

def compute_all_metrics(J, J_bond, J_nonbond, print_results=False):
    ms_bond, ms_nonbond = mean_strength(J_bond, J_nonbond)
    ac = algebraic_connectivity(J_nonbond)
    ki = kirchhoff_index(J)
    ee = estrada_index(J)
    h_bond = entropy_of_weights(J_bond)
    h_nonbond = entropy_of_weights(J_nonbond)
    
    if print_results:
        print("===== Network Connectivity Metrics =====")
        print(f"Mean Strength Bond:         {ms_bond:.4f}")
        print(f"Mean Strength Nonbond:      {ms_nonbond:.4f}")
        print(f"Algebraic Connectivity λ₂:  {ac:.4f}")
        print(f"Inverse Kirchhoff Index:    {1/ki:.4f}")
        print(f"Estrada Index:              {ee:.4f}")
        print(f"Entropy of Weights Bond:         {h_bond:.4f}")
        print(f"Entropy of Weights Nonbond:         {h_nonbond:.4f}")
        print("========================================")
    else:
        data = {
            "Mean_Strength_Bond": [ms_bond],
            "Mean_Strength_Nonbond": [ms_nonbond],
            "Algebraic_Connectivity": [ac],
            "Inverse_Kirchhoff_Index": [1/ki],
            "Estrada_Index": [ee],
            "Entropy_of_Weights_bond": [h_bond],
            "Entropy_of_Weights_nonbond": [h_nonbond]
        }
        df = pd.DataFrame(data)
        df = df.round(4)
        df.to_csv("network.csv", index=False)

if __name__ == "__main__":
    compute_all_metrics(J, J_bond, J_nonbond)
