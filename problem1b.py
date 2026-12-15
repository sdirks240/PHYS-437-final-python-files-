
import numpy as np

# Problem 1(b)


# Physical constants
B = 7.619964  # eV Angstrom^2

# Geometry
dCC = 1.54   # Angstrom
dCH = 1.09   # Angstrom

# On-site energies (eV)
eps_s = -19.38
eps_p = -11.07
eps_H = -13.60

# Harrison coefficients
eta_ss = -1.32
eta_sp = 1.42
eta_pp_sigma = 2.22
eta_pp_pi = -0.63

# Calculate hopping integrals
def hopping(d):
    factor = B / d**2
    return {
        "ss": eta_ss * factor,
        "sp": eta_sp * factor,
        "pp_sigma": eta_pp_sigma * factor,
        "pp_pi": eta_pp_pi * factor
    }

Vcc = hopping(dCC)
Vch = hopping(dCH)

print("C-C hopping integrals (eV):")
for key, value in Vcc.items():
    print(f"{key}: {value:.8f}")

print("\nC-H hopping integrals (eV):")
for key in ["ss", "sp"]:
    print(f"{key}: {Vch[key]:.8f}")



C = np.zeros((6, 3))

for j in range(6):
    theta = j * np.pi / 3

    C[j] = [
        (2 * np.sqrt(2) / 3) * dCC * np.cos(theta),
        (2 * np.sqrt(2) / 3) * dCC * np.sin(theta),
        (dCC / 6) * (-1)**j
    ]




b_minus = np.zeros((6, 3))
b_plus = np.zeros((6, 3))
n_vec = np.zeros((6, 3))

H_positions = np.zeros((6, 2, 3))
h_directions = np.zeros((6, 2, 3))

for j in range(6):

    jm = (j - 1) % 6
    jp = (j + 1) % 6

    b_minus[j] = (C[jm] - C[j]) / dCC
    b_plus[j] = (C[jp] - C[j]) / dCC

    cross = np.cross(b_minus[j], b_plus[j])
    n_vec[j] = cross / np.linalg.norm(cross)

    # Hydrogen directions
    h_plus = -(b_minus[j] + b_plus[j]) / 2 \
             + np.sqrt(2/3) * n_vec[j]

    h_minus = -(b_minus[j] + b_plus[j]) / 2 \
              - np.sqrt(2/3) * n_vec[j]

    h_directions[j, 0] = h_plus
    h_directions[j, 1] = h_minus

    H_positions[j, 0] = C[j] + dCH * h_plus
    H_positions[j, 1] = C[j] + dCH * h_minus



print("\nGEOMETRY VERIFICATION")

cc_lengths = []
ch_lengths = []
angle_errors = []

for j in range(6):

    jm = (j - 1) % 6
    jp = (j + 1) % 6

    cc_lengths.append(np.linalg.norm(C[jp] - C[j]))
    cc_lengths.append(np.linalg.norm(C[jm] - C[j]))

    for k in range(2):
        ch_lengths.append(
            np.linalg.norm(H_positions[j, k] - C[j])
        )

    # Four local bond directions at carbon j
    bonds = np.array([
        b_minus[j],
        b_plus[j],
        h_directions[j, 0],
        h_directions[j, 1]
    ])

    for a in range(4):
        for b in range(a + 1, 4):
            cosine = np.dot(bonds[a], bonds[b])
            angle_errors.append(abs(cosine + 1/3))

print("C-C lengths:", np.array(cc_lengths))
print("C-H lengths:", np.array(ch_lengths))

print("Maximum C-C length error:",
      np.max(np.abs(np.array(cc_lengths) - dCC)))

print("Maximum C-H length error:",
      np.max(np.abs(np.array(ch_lengths) - dCH)))

print("Maximum tetrahedral cosine error:",
      np.max(angle_errors))

assert np.allclose(cc_lengths, dCC, atol=1e-10)
assert np.allclose(ch_lengths, dCH, atol=1e-10)
assert np.max(angle_errors) < 1e-10

print("Geometry verification PASSED.")


def cc_block(direction, V):
    """
    Carbon-carbon hopping block.
    Orbital ordering: s, px, py, pz.
    Direction points from first carbon to second carbon.
    """

    l, m, n = direction

    Vss = V["ss"]
    Vsp = V["sp"]
    Vsig = V["pp_sigma"]
    Vpi = V["pp_pi"]

    P = np.zeros((3, 3))

    direction_vector = np.array([l, m, n])

    for a in range(3):
        for b in range(3):
            P[a, b] = (
                direction_vector[a] * direction_vector[b]
                * (Vsig - Vpi)
            )

            if a == b:
                P[a, b] += Vpi

    block = np.zeros((4, 4))

    block[0, 0] = Vss
    block[0, 1:] = Vsp * direction_vector
    block[1:, 0] = -Vsp * direction_vector
    block[1:, 1:] = P

    return block


def ch_block(direction, V):
    """
    Carbon-hydrogen hopping block.
    """

    l, m, n = direction

    return np.array([
        [V["ss"]],
        [l * V["sp"]],
        [m * V["sp"]],
        [n * V["sp"]]
    ])


# Construct full 36 x 36 Hamiltonian


H = np.zeros((36, 36), dtype=float)

for j in range(6):

    start = 4 * j

    H[start, start] = eps_s

    for a in range(1, 4):
        H[start + a, start + a] = eps_p


for k in range(24, 36):
    H[k, k] = eps_H


for j in range(6):

    jp = (j + 1) % 6

    i0 = 4 * j
    i1 = 4 * jp

    block = cc_block(b_plus[j], Vcc)

    H[i0:i0+4, i1:i1+4] = block
    H[i1:i1+4, i0:i0+4] = block.T


for j in range(6):

    carbon_start = 4 * j

    for sign in range(2):

        hydrogen_index = 24 + 2*j + sign

        block = ch_block(h_directions[j, sign], Vch)

        H[carbon_start:carbon_start+4,
          hydrogen_index] = block[:, 0]

        H[hydrogen_index,
          carbon_start:carbon_start+4] = block[:, 0]




hermiticity_error = np.max(np.abs(H - H.T))

print("\nHAMILTONIAN VERIFICATION")
print("Hamiltonian dimensions:", H.shape)
print("Hermiticity error:", hermiticity_error)

assert H.shape == (36, 36)
assert hermiticity_error < 1e-12

print("Hermiticity verification PASSED.")

np.save("cyclohexane_H.npy", H)
