
import numpy as np
import problem1b as p1b


# Problem 1(d)

# Original Hamiltonian and geometry
H_original = p1b.H
C_original = p1b.C
H_positions_original = p1b.H_positions

dCC = p1b.dCC
dCH = p1b.dCH

Vcc = p1b.Vcc
Vch = p1b.Vch


#  Define rotation


ax = np.deg2rad(31.0)
ay = np.deg2rad(47.0)
az = np.deg2rad(23.0)

Rx = np.array([
    [1, 0, 0],
    [0, np.cos(ax), -np.sin(ax)],
    [0, np.sin(ax), np.cos(ax)]
])

Ry = np.array([
    [np.cos(ay), 0, np.sin(ay)],
    [0, 1, 0],
    [-np.sin(ay), 0, np.cos(ay)]
])

Rz = np.array([
    [np.cos(az), -np.sin(az), 0],
    [np.sin(az), np.cos(az), 0],
    [0, 0, 1]
])

R = Rz @ Ry @ Rx

print("Rotation orthogonality error:",
      np.max(np.abs(R.T @ R - np.eye(3))))

assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)


C_rot = C_original @ R.T
H_positions_rot = H_positions_original @ R.T


b_plus_rot = np.zeros((6, 3))
h_directions_rot = np.zeros((6, 2, 3))

for j in range(6):

    jp = (j + 1) % 6

    b_plus_rot[j] = (
        C_rot[jp] - C_rot[j]
    ) / dCC

    for sign in range(2):

        h_directions_rot[j, sign] = (
            H_positions_rot[j, sign] - C_rot[j]
        ) / dCH




H_rot = np.zeros((36, 36), dtype=float)


for j in range(6):

    start = 4 * j

    H_rot[start, start] = p1b.eps_s

    for a in range(1, 4):
        H_rot[start + a, start + a] = p1b.eps_p


for k in range(24, 36):
    H_rot[k, k] = p1b.eps_H


for j in range(6):

    jp = (j + 1) % 6

    i0 = 4 * j
    i1 = 4 * jp

    block = p1b.cc_block(b_plus_rot[j], Vcc)

    H_rot[i0:i0+4, i1:i1+4] = block
    H_rot[i1:i1+4, i0:i0+4] = block.T


for j in range(6):

    carbon_start = 4 * j

    for sign in range(2):

        hydrogen_index = 24 + 2*j + sign

        block = p1b.ch_block(
            h_directions_rot[j, sign], Vch
        )

        H_rot[carbon_start:carbon_start+4,
              hydrogen_index] = block[:, 0]

        H_rot[hydrogen_index,
              carbon_start:carbon_start+4] = block[:, 0]




hermiticity_error = np.max(
    np.abs(H_rot - H_rot.conj().T)
)

print("\nRotated Hamiltonian Hermiticity error:",
      hermiticity_error)

assert hermiticity_error < 1e-12




U = np.eye(36)


Q = np.zeros((4, 4))

Q[0, 0] = 1.0
Q[1:4, 1:4] = R

for j in range(6):

    start = 4 * j

    U[start:start+4, start:start+4] = Q






H_transformed = U @ H_original @ U.T

transformation_error = np.max(
    np.abs(H_rot - H_transformed)
)

print("\nHamiltonian transformation error:",
      transformation_error)

assert transformation_error < 1e-10



# Diagonalize both Hamiltonians


E_original = np.linalg.eigvalsh(H_original)
E_rotated = np.linalg.eigvalsh(H_rot)

spectrum_error = np.max(
    np.abs(E_original - E_rotated)
)

print("\nROTATIONAL INVARIANCE RESULTS")
print("--------------------------------")

print("Maximum eigenvalue difference:",
      spectrum_error)

print("\nOriginal HOMO:", E_original[17], "eV")
print("Rotated HOMO: ", E_rotated[17], "eV")

print("Original LUMO:", E_original[18], "eV")
print("Rotated LUMO: ", E_rotated[18], "eV")

print("Original gap:", E_original[18] - E_original[17], "eV")
print("Rotated gap: ", E_rotated[18] - E_rotated[17], "eV")

assert np.allclose(
    E_original,
    E_rotated,
    atol=1e-10,
    rtol=1e-10
)

print("\nROTATIONAL INVARIANCE PASSED.")
