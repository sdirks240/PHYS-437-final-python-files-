
import numpy as np

#Problem 5b

hbar = 6.582119569e-16  # eV s
c = 299792458           # m/s


eps_r = 4.0 + 3.0j
photon_energy = 2.00    # eV


N = np.sqrt(eps_r)

n = N.real
kappa = N.imag

assert np.allclose(N**2, eps_r)

print("Complex refractive index")
print(f"n     = {n:.8f}")
print(f"kappa = {kappa:.8f}")


R = abs((N - 1)/(N + 1))**2

print("\nReflectivity")
print(f"R = {R:.8f}")
print(f"R = {100*R:.4f} %")


omega = photon_energy / hbar


alpha_abs = 2*kappa*omega/c

print("\nAbsorption")
print(f"omega = {omega:.6e} rad/s")
print(f"alpha_abs = {alpha_abs:.6e} m^-1")


delta_I = 1/alpha_abs
delta_nm = delta_I * 1e9

print("\nIntensity penetration depth")
print(f"delta_I = {delta_I:.6e} m")
print(f"delta_I = {delta_nm:.4f} nm")



assert np.isclose(n**2 - kappa**2, 4.0)
assert np.isclose(2*n*kappa, 3.0)


assert np.isclose(alpha_abs, 2*kappa*omega/c)


assert np.isclose(alpha_abs*delta_I, 1.0)

print("\nAll numerical consistency checks passed.")
