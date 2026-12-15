
import numpy as np

import matplotlib.pyplot as plt
# Problem 5a


B = 7.619964       # eV Angstrom^2
alpha = B / 2
Delta = 2.00       # eV
P = 8.00           # eV Angstrom

deltas = [0.002, 0.001, 0.0005]


def H(q):
    return np.array([
        [alpha*q**2 + Delta/2, P*q],
        [P*q, alpha*q**2 - Delta/2]
    ], dtype=complex)


def eigenvalues(q):
    h = H(q)

    
    assert np.allclose(h, h.conj().T), \
        "Hamiltonian is not Hermitian!"

    return np.linalg.eigvalsh(h)


def exact_bands(q):
    root = np.sqrt((Delta/2)**2 + (P*q)**2)

    Ec = alpha*q**2 + root
    Ev = alpha*q**2 - root

    return Ev, Ec


for q in [0.0, 0.01, 0.05, 0.12]:
    numerical = eigenvalues(q)
    analytical = exact_bands(q)

    assert np.allclose(
        numerical, analytical, atol=1e-12
    )

print("Hermiticity and analytical eigenvalue checks passed.")


E0 = eigenvalues(0.0)

print("\nFinite-difference effective masses")
print("delta q (1/A) | mc/me       | mv/me")
print("-" * 48)

for dq in deltas:

    Ep = eigenvalues(dq)
    Em = eigenvalues(-dq)

    curvature_c = (
        Ep[1] + Em[1] - 2*E0[1]
    ) / dq**2

    curvature_v = (
        Ep[0] + Em[0] - 2*E0[0]
    ) / dq**2

    mc = B / curvature_c
    mv = B / curvature_v

    print(
        f"{dq:12.6f} | "
        f"{mc:11.8f} | {mv:11.8f}"
    )



mc_pert = B / (2*(alpha + P**2/Delta))
mv_pert = B / (2*(alpha - P**2/Delta))
mh_pert = -mv_pert

print("\nPerturbation theory results")
print(f"Conduction mass = {mc_pert:.8f} me")
print(f"Valence mass    = {mv_pert:.8f} me")
print(f"Hole mass       = {mh_pert:.8f} me")
















q = np.linspace(-0.12, 0.12, 500)


Ec_exact = np.zeros_like(q)
Ev_exact = np.zeros_like(q)

for i, qi in enumerate(q):
    values = eigenvalues(qi)
    Ev_exact[i] = values[0]
    Ec_exact[i] = values[1]


Ec_quad = Delta/2 + (alpha + P**2/Delta)*q**2
Ev_quad = -Delta/2 + (alpha - P**2/Delta)*q**2

# Plot
plt.figure(figsize=(8, 6))

plt.plot(q, Ec_exact, 'b-', linewidth=2,
         label='Exact conduction band')

plt.plot(q, Ev_exact, 'r-', linewidth=2,
         label='Exact valence band')

plt.plot(q, Ec_quad, 'b--', linewidth=2,
         label='Quadratic conduction band')

plt.plot(q, Ev_quad, 'r--', linewidth=2,
         label='Quadratic valence band')

plt.xlabel(r'$q$ ($\mathrm{\AA}^{-1}$)')
plt.ylabel('Energy (eV)')

plt.title('Exact and Perturbative Band Dispersions')

plt.axhline(0, color='gray', linewidth=0.7)
plt.axvline(0, color='gray', linewidth=0.7)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig('problem5a_bands.png', dpi=300)
plt.show()

