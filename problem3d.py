
import numpy as np


# Problem 3(d)


# Constants
B = 7.619964
d = 2.35
a = 4 * d / np.sqrt(3)


scale = B / d**2

Vss = -1.32 * scale
Vsp = 1.42 * scale
Vpp_sigma = 2.22 * scale
Vpp_pi = -0.63 * scale

Delta = Vpp_sigma - Vpp_pi
Vsstar_p = 2.94


lam = 0.044 / 1.5


D = np.diag([
    -14.79,
    -7.59,
    -7.59,
    -7.59,
    -3.21
])


directions = np.array([
    [ 1,  1,  1],
    [ 1, -1, -1],
    [-1,  1, -1],
    [-1, -1,  1]
]) / np.sqrt(3)




def bond_hamiltonian(u):

    h = np.zeros((5, 5), dtype=float)

    h[0, 0] = Vss

    h[0, 1:4] = Vsp * u
    h[1:4, 0] = -Vsp * u

    for i in range(3):
        for j in range(3):

            h[i+1, j+1] = (
                Vpp_pi * (i == j)
                + Delta * u[i] * u[j]
            )

    h[4, 1:4] = Vsstar_p * u
    h[1:4, 4] = -Vsstar_p * u

    return h




T = np.zeros((5, 5), dtype=complex)

for u in directions:
    T += bond_hamiltonian(u)

H10 = np.block([
    [D, T],
    [T.conj().T, D]
])




eps = np.zeros((3, 3, 3))

eps[0, 1, 2] = 1
eps[1, 2, 0] = 1
eps[2, 0, 1] = 1

eps[0, 2, 1] = -1
eps[2, 1, 0] = -1
eps[1, 0, 2] = -1


L = np.zeros((3, 3, 3), dtype=complex)

for k in range(3):
    for i in range(3):
        for j in range(3):
            L[k, i, j] = -1j * eps[k, i, j]

Lx, Ly, Lz = L




sigma_x = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

sigma_y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

sigma_z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)

sigma = [sigma_x, sigma_y, sigma_z]



I2 = np.eye(2)


H20 = np.kron(H10, I2)


for site in range(2):

  

    indices = []

    for orbital in range(1, 4):
        orbital_index = site * 5 + orbital

        indices.extend([
            2 * orbital_index,
            2 * orbital_index + 1
        ])

    indices = np.array(indices)

   
    Hso_local = np.zeros((6, 6), dtype=complex)

    for k in range(3):
        Hso_local += np.kron(L[k], sigma[k])

    Hso_local *= lam / 2

   
    H20[np.ix_(indices, indices)] += Hso_local




hermiticity_error = np.max(
    np.abs(H20 - H20.conj().T)
)

print("Hermiticity error:", hermiticity_error)

assert hermiticity_error < 1e-12




eigenvalues = np.linalg.eigvalsh(H20)

print("\nAll 20 spinful eigenvalues (eV):")

for i, energy in enumerate(eigenvalues):
    print(f"State {i+1:2d}: {energy:.10f}")



tpp = (4/3) * (Vpp_sigma + 2 * Vpp_pi)

Ep = -7.59 - tpp

E_j32 = Ep + lam / 2
E_j12 = Ep - lam

print("\nAnalytical predictions:")
print("Unperturbed p bonding energy:", Ep)
print("j = 3/2 energy:", E_j32)
print("j = 1/2 energy:", E_j12)
print("Expected splitting:", 1.5 * lam)




def degeneracy_groups(values, tolerance=1e-8):

    groups = []

    for energy in values:

        if not groups or abs(
            energy - groups[-1][0]
        ) > tolerance:

            groups.append([energy, 1])

        else:
            groups[-1][1] += 1

    return groups


print("\nNumerical degeneracy groups:")

for energy, degeneracy in degeneracy_groups(eigenvalues):
    print(
        f"Energy = {energy:.10f} eV, "
        f"Degeneracy = {degeneracy}"
    )




j32_indices = np.where(
    np.abs(eigenvalues - E_j32) < 1e-8
)[0]

j12_indices = np.where(
    np.abs(eigenvalues - E_j12) < 1e-8
)[0]

print("\nValence-edge verification:")
print("j=3/2 numerical degeneracy:", len(j32_indices))
print("j=1/2 numerical degeneracy:", len(j12_indices))

assert len(j32_indices) == 4
assert len(j12_indices) == 2

assert np.max(
    np.abs(eigenvalues[j32_indices] - E_j32)
) < 1e-8

assert np.max(
    np.abs(eigenvalues[j12_indices] - E_j12)
) < 1e-8

print("\nAll spin-orbit verification checks passed.")
