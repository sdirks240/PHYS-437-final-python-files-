
import numpy as np
import matplotlib.pyplot as plt

#Problem 5c

eps0 = 8.8541878128e-12  # F/m
chi = 100e-12            # m/V
E0 = 1e7                 # V/m

P0 = eps0 * chi * E0**2



b = np.array([1, 1, 0], dtype=float)
b = b / np.linalg.norm(b)



u = np.linspace(0, 2*np.pi, 1000)


E = E0 * np.outer(np.cos(u), b)

Ex = E[:, 0]
Ey = E[:, 1]
Ez = E[:, 2]



Px = 2 * eps0 * chi * Ey * Ez
Py = 2 * eps0 * chi * Ex * Ez
Pz = 2 * eps0 * chi * Ex * Ey



design_matrix = np.column_stack([
    np.ones(len(u)),
    np.cos(2*u)
])

coefficients, residuals, rank, singular_values = (
    np.linalg.lstsq(design_matrix, Pz, rcond=None)
)

C_fit, A_fit = coefficients


C_exact = P0 / 2
A_exact = P0 / 2

print("Time-trace fit for [110] field")
print(f"Fitted DC contribution = {C_fit:.10e} C/m^2")
print(f"Exact DC contribution  = {C_exact:.10e} C/m^2")

print(f"Fitted 2w amplitude    = {A_fit:.10e} C/m^2")
print(f"Exact 2w amplitude     = {A_exact:.10e} C/m^2")



assert np.isclose(C_fit, C_exact, rtol=1e-10)
assert np.isclose(A_fit, A_exact, rtol=1e-10)

print("\nTime-trace fitting verification passed.")



P_fit = C_fit + A_fit*np.cos(2*u)

plt.figure(figsize=(8, 5))

plt.plot(
    u, Pz,
    'b-',
    linewidth=2,
    label='Sampled polarization'
)

plt.plot(
    u, P_fit,
    'r--',
    linewidth=2,
    label='Fitted DC + second harmonic'
)

plt.xlabel(r'Optical phase $\omega t$')
plt.ylabel(r'$P_z^{(2)}$ (C/m$^2$)')
plt.title('Second-Harmonic Polarization: [110] Field')

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig('problem5c_time_trace.png', dpi=300)
plt.show()
