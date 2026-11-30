import numpy as np
import scipy.linalg as la
import scipy.signal as signal
import matplotlib.pyplot as plt


m = 1.83      # Mass of one floor (kg)
L = 0.2       # Column length (m)
b = 0.08      # Column width (m)
E = 210e9     # Young's Modulus (Pa)
d = 0.001     # Column thickness (m)
I = b * d**3 / 12
k = (24 * E * I) / (L**3)

M_bldg = m * np.eye(3)
K_bldg = k * np.array([
    [ 2, -1,  0],
    [-1,  2, -1],
    [ 0, -1,  1]
], dtype=float)
#C_bldg = 0.001 * K_bldg
C_bldg = np.zeros((3, 3)) 

# Natural frequencies & mode shapes (V_0.T @ M @ V_0 = I)
eigvals_0, V_0 = la.eigh(K_bldg, M_bldg)
w_n = np.sqrt(eigvals_0)
f_n = w_n / (2 * np.pi)

def assemble(m_a, target_freqs, host_floors, modes, zeta_scale=1.0):

    m_a = np.asarray(m_a, dtype=float)
    target_freqs = np.asarray(target_freqs, dtype=float)
    n = len(m_a)
    N = 3 + n

    mu = m_a * V_0[host_floors, modes] ** 2
    w_a = target_freqs / (1 + mu)
    k_a = m_a * w_a**2
    zeta_a = np.sqrt(3 * mu / (8 * (1 + mu) ** 3)) * zeta_scale
    c_a = 2 * zeta_a * m_a * w_a

    M = np.zeros((N, N))
    M[:3, :3] = M_bldg
    M[3:, 3:] = np.diag(m_a)

    K = np.zeros((N, N))
    K[:3, :3] = K_bldg
    C = np.zeros((N, N))
    C[:3, :3] = C_bldg

    for i in range(n):
        fl = host_floors[i]
        a = 3 + i
        K[fl, fl] += k_a[i]; K[fl, a] -= k_a[i]
        K[a, fl] -= k_a[i];  K[a, a] += k_a[i]
        C[fl, fl] += c_a[i]; C[fl, a] -= c_a[i]
        C[a, fl] -= c_a[i];  C[a, a] += c_a[i]

    return M, C, K, k_a, c_a, zeta_a, mu

def get_frf(M_mat, C_mat, K_mat, w_vals, output_floor=2):
    n = M_mat.shape[0]
    F = np.zeros(n)
    F[0] = 1.0
    amp = np.zeros(len(w_vals))
    for idx, w in enumerate(w_vals):
        Z = K_mat - (w**2) * M_mat + 1j * w * C_mat
        amp[idx] = np.abs(np.linalg.solve(Z, F)[output_floor])
    return amp

def build_state_space(M_mat, C_mat, K_mat, input_dof=0, output_dof=2):
    n = M_mat.shape[0]
    M_inv = np.linalg.inv(M_mat)
    A = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [-M_inv @ K_mat,   -M_inv @ C_mat]
    ])
    B = np.block([[np.zeros((n, 1))], [M_inv[:, [input_dof]]]])
    C_out = np.zeros((1, 2 * n))
    C_out[0, output_dof] = 1.0
    return signal.StateSpace(A, B, C_out, np.zeros((1, 1)))

def report_poles(M_mat, C_mat, K_mat, title):
    n = M_mat.shape[0]
    M_inv = np.linalg.inv(M_mat)
    A = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [-M_inv @ K_mat,   -M_inv @ C_mat]
    ])
    p = la.eigvals(A)
    p = p[p.imag > 1e-9]
    p = p[np.argsort(np.abs(p))]
    assert np.all(la.eigvals(A).real < 0), "Unstable"

w_vals = np.linspace(1, 120, 2000)
f_vals = w_vals / (2 * np.pi)
frf_uncontrolled = get_frf(M_bldg, C_bldg, K_bldg, w_vals)

# ONE DAMPER PER FLOOR TO DAMP ALL 3 MODES
m_a_std = np.array([0.08, 0.08, 0.08])
modes_123 = [0, 1, 2]
tgt_123 = w_n[modes_123]

# Best placement: each mode's damper sits where that mode peaks (0.545 mass-normalised)
#   Mode 1 -> Floor 3, Mode 2 -> Floor 1, Mode 3 -> Floor 2
floors_opt = [2, 0, 1]
M_t2, C_t2, K_t2, ka_t2, ca_t2, za_t2, mu_t2 = assemble(
    m_a_std, tgt_123, floors_opt, modes_123, zeta_scale=1.0)
frf_t2_opt = get_frf(M_t2, C_t2, K_t2, w_vals)

# Worst placement: every damper sits at its mode's SMALLEST amplitude
#   Mode 1 -> Floor 1, Mode 2 -> Floor 2, Mode 3 -> Floor 3
floors_bad = [0, 1, 2]
M_t2b, C_t2b, K_t2b, _, _, _, mu_t2b = assemble(
    m_a_std, tgt_123, floors_bad, modes_123, zeta_scale=1.0)
frf_t2_bad = get_frf(M_t2b, C_t2b, K_t2b, w_vals)

print("\nOne Damper per floor (Optimal):")
for i in range(3):
    print(f"  Mode {modes_123[i]+1} Damper on Floor {floors_opt[i]+1}: "
          f"k = {ka_t2[i]:.2f} N/m, c = {ca_t2[i]:.3f} Ns/m")

report_poles(M_t2, C_t2, K_t2, "Optimal")

plt.figure(figsize=(9, 4.5))
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.6, label='Normal Building')
plt.semilogy(f_vals, frf_t2_bad, 'orange', alpha=0.8, label='3 Dampers @ Worst')
plt.semilogy(f_vals, frf_t2_opt, 'r-', linewidth=1.6, label='3 Dampers @ Best')
plt.title('Reducing all three resonances')
plt.xlabel('Freq (Hz)')
plt.ylabel('|Displacement| (m/N)')
plt.legend()
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()

# TRANSIENT IMPULSE & STEP RESPONSE
sys_0 = build_state_space(M_bldg, C_bldg, K_bldg)
sys_t2 = build_state_space(M_t2, C_t2, K_t2)

t = np.linspace(0, 4.0, 2000)
_, y_imp_0 = signal.impulse(sys_0, T=t)
_, y_imp_c = signal.impulse(sys_t2, T=t)
_, y_stp_0 = signal.step(sys_0, T=t)
_, y_stp_c = signal.step(sys_t2, T=t)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax1.plot(t, y_imp_0, 'k--', alpha=0.6, label='No dampers')
ax1.plot(t, y_imp_c, 'b-', linewidth=1.2, label='With 3 dampers')
ax1.set_ylabel('Impulse Disp (m)')
ax1.set_title('Transient Impulse & Step Responses')
ax1.legend()
ax1.grid(True)

ax2.plot(t, y_stp_0, 'k--', alpha=0.6, label='No dampers')
ax2.plot(t, y_stp_c, 'g-', linewidth=1.2, label='With 3 dampers')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Step Disp (m)')
ax2.legend()
ax2.grid(True)
fig.tight_layout()


# EFFECT OF ABSORBER DAMPING
plt.figure(figsize=(9, 4.5))
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.5, label='No dampers')

for scale, label, col in [
    (0.05, 'Under-damped', 'c'),
    (1.00, 'Optimal damping', 'r'),
    (5.00, 'Over-damped', 'm')
]:
    M_d, C_d, K_d, *_ = assemble(m_a_std, tgt_123, floors_opt, modes_123, zeta_scale=scale)
    plt.semilogy(f_vals, get_frf(M_d, C_d, K_d, w_vals),
                 color=col, linewidth=1.4, label=label)

plt.xlim([1.5, 5.0])
plt.title('Sensitivity to Absorber Damping')
plt.xlabel('Freq (Hz)')
plt.ylabel('|Displacement| (m/N)')
plt.legend()
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()


# FLATTEN MODE 1

#Single damper on Floor 3
M_single, C_single, K_single, ka_s, ca_s, _, mu_s = assemble(
    m_a=[0.24], target_freqs=[w_n[0]], host_floors=[2], modes=[0], zeta_scale=1.0)
frf_single = get_frf(M_single, C_single, K_single, w_vals)

#3 staggered dampers on Floor 3
stagger_factors = np.array([0.87, 1.00, 1.15])
M_mt, C_mt, K_mt, ka_t5, ca_t5, _, mu_t5 = assemble(
    m_a=[0.08, 0.08, 0.08],
    target_freqs=w_n[0] * stagger_factors,
    host_floors=[2, 2, 2],
    modes=[0, 0, 0],
    zeta_scale=0.8
)
frf_mtmd = get_frf(M_mt, C_mt, K_mt, w_vals)

print(f"\nSingle damper: mu_eff = {mu_s[0]:.4f}, k_a = {ka_s[0]:.2f} N/m, c_a = {ca_s[0]:.3f} Ns/m")
print("3 dampers on Floor 3:")
for i in range(3):
    print(f"  TMD {i+1} ({stagger_factors[i]:.2f}*w1): target = "
          f"{(w_n[0]*stagger_factors[i])/(2*np.pi):.2f} Hz | mu_eff = {mu_t5[i]:.4f} | k_a = {ka_t5[i]:.2f} N/m")

report_poles(M_single, C_single, K_single, "Single damper")
report_poles(M_mt, C_mt, K_mt, "MTMD")

plt.figure(figsize=(9, 4.5))
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.5, label='Undamped Building')
plt.semilogy(f_vals, frf_single, 'b-', alpha=0.8, label='Single Damper on Floor 3')
plt.semilogy(f_vals, frf_mtmd, 'r-', linewidth=1.8, label='3 Dampers on Floor 3')
plt.xlim([1.5, 5.0])
plt.title('One damper vs three dampers')
plt.xlabel('Freq (Hz)')
plt.ylabel('|Displacement| (m/N)')
plt.legend()
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()

plt.show()
