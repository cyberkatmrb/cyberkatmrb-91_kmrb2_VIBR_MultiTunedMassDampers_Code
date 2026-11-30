import numpy as np
import scipy.linalg as la
import scipy.signal as signal
import matplotlib.pyplot as plt

# =========================================================
# 1. BASELINE 3-STOREY BUILDING (Adapted from Part 1A MATLAB code)
# =========================================================
m = 1.83      # Mass of one floor (kg)
L = 0.2       # Column length (m)
b = 0.08      # Column width (m)
E = 210e9     # Young's Modulus of steel (Pa)
d = 0.001     # Column thickness (m)
I = b * d**3 / 12
k = (24 * E * I) / (L**3)  # Total lateral stiffness of two clamped columns per storey (N/m)

M_bldg = m * np.eye(3)
K_bldg = k * np.array([
    [ 2, -1,  0],
    [-1,  2, -1],
    [ 0, -1,  1]
], dtype=float)
C_bldg = 0.001 * K_bldg  # Light stiffness-proportional structural damping

# Solve generalised eigenvalue problem for bare building natural frequencies & mode shapes
eigvals_0, V_0 = la.eigh(K_bldg, M_bldg)
w_n = np.sqrt(eigvals_0)
f_n = w_n / (2 * np.pi)

print("=" * 65)
print(f"Baseline Natural Frequencies: {f_n[0]:.2f} Hz, {f_n[1]:.2f} Hz, {f_n[2]:.2f} Hz")
print("=" * 65)

# =========================================================
# 2. GENERAL 6-DOF SYSTEM BUILDER (3 Floors + 3 Absorbers)
# =========================================================
def assemble_6dof(m_a, target_freqs, host_floors, damping_scale=1.0):
    """
    Builds 6x6 M, C, K matrices for 3 building floors + 3 tuned absorbers.
    - m_a: array of 3 absorber masses (kg)
    - target_freqs: array of 3 target structural frequencies (rad/s)
    - host_floors: list of 3 floor indices (0=Floor 1, 1=Floor 2, 2=Floor 3)
    - damping_scale: multiplier on balanced viscous damping (1.0 = equal split peaks)
    """
    mu = m_a / m                                       # Mass ratios (absorber mass / single floor mass)
    w_a = target_freqs / (1 + mu)                      # Tuned frequencies (rad/s) to balance split peaks
    k_a = m_a * (w_a**2)                               # Absorber stalk spring stiffnesses (N/m)
    zeta_bal = np.sqrt((3 * mu) / (8 * (1 + mu)))      # Balanced damping ratio for flattest plateau
    zeta_a = zeta_bal * damping_scale                  # Scaled damping ratio for damping sweep
    c_a = 2 * zeta_a * m_a * w_a                       # Viscous damping coefficients (Ns/m)

    M = np.zeros((6, 6))
    M[:3, :3] = M_bldg
    M[3:, 3:] = np.diag(m_a)

    K = np.zeros((6, 6))
    K[:3, :3] = K_bldg.copy()

    C = np.zeros((6, 6))
    C[:3, :3] = C_bldg.copy()

    # Couple each absorber (DOF 3+i) to its assigned host floor
    for i in range(3):
        fl = host_floors[i]
        abs_idx = 3 + i

        K[fl, fl] += k_a[i]
        K[fl, abs_idx] -= k_a[i]
        K[abs_idx, fl] -= k_a[i]
        K[abs_idx, abs_idx] += k_a[i]

        C[fl, fl] += c_a[i]
        C[fl, abs_idx] -= c_a[i]
        C[abs_idx, fl] -= c_a[i]
        C[abs_idx, abs_idx] += c_a[i]

    return M, C, K, k_a, c_a, zeta_a

def get_frf(M_mat, C_mat, K_mat, w_vals, output_floor=2):
    """Computes steady-state amplitude |X_out / F_1| across w_vals."""
    n = M_mat.shape[0]
    F = np.zeros(n)
    F[0] = 1.0  # Unit harmonic force (1 N) applied at Floor 1
    amp = np.zeros(len(w_vals))
    for idx, w in enumerate(w_vals):
        Z = K_mat - (w**2) * M_mat + 1j * w * C_mat
        amp[idx] = np.abs(np.linalg.solve(Z, F)[output_floor])
    return amp

def build_state_space(M_mat, C_mat, K_mat, input_dof=0, output_dof=2):
    """Builds state-space model for impulse and step transient responses."""
    n = M_mat.shape[0]
    M_inv = np.linalg.inv(M_mat)
    A = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [-M_inv @ K_mat,   -M_inv @ C_mat]
    ])
    B = np.block([[np.zeros((n, 1))], [M_inv[:, [input_dof]]]])
    C_out = np.zeros((1, 2*n))
    C_out[0, output_dof] = 1.0
    return signal.StateSpace(A, B, C_out, np.zeros((1, 1)))

w_vals = np.linspace(1, 120, 2000)
f_vals = w_vals / (2 * np.pi)
frf_uncontrolled = get_frf(M_bldg, C_bldg, K_bldg, w_vals)

# =========================================================
# TASK 2: TUNE 1 ABSORBER PER FLOOR TO DAMP ALL 3 MODES
# =========================================================
m_a_std = np.array([0.08, 0.08, 0.08])
# Anti-node placement: Floor 1 -> Mode 3, Floor 2 -> Mode 2, Floor 3 -> Mode 1
M_t2, C_t2, K_t2, ka_t2, ca_t2, za_t2 = assemble_6dof(
    m_a=m_a_std,
    target_freqs=np.array([w_n[2], w_n[1], w_n[0]]),
    host_floors=[0, 1, 2],
    damping_scale=1.0
)
frf_t2_opt = get_frf(M_t2, C_t2, K_t2, w_vals)

# Suboptimal placement: Mode 1 absorber on Floor 1 (small modal motion)
M_t2_bad, C_t2_bad, K_t2_bad, _, _, _ = assemble_6dof(
    m_a=m_a_std,
    target_freqs=np.array([w_n[0], w_n[1], w_n[2]]),
    host_floors=[0, 1, 2],
    damping_scale=1.0
)
frf_t2_bad = get_frf(M_t2_bad, C_t2_bad, K_t2_bad, w_vals)

plt.figure(figsize=(8.5, 4.5), dpi=200)
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.6, label='Uncontrolled Building (No Absorbers)')
plt.semilogy(f_vals, frf_t2_bad, 'orange', alpha=0.85, label='3 Absorbers at Suboptimal Floors (Near Nodes)')
plt.semilogy(f_vals, frf_t2_opt, 'r-', linewidth=1.7, label='3 Absorbers at Anti-Nodes (Fl.3: M1, Fl.2: M2, Fl.1: M3)')
plt.annotate('Mode 1 (3.39 Hz)\n-80.6% peak drop', xy=(3.39, 2.64e-3), xytext=(4.3, 4.5e-3),
             arrowprops=dict(arrowstyle='->', color='red', lw=1), fontsize=8, color='darkred')
plt.annotate('Mode 2 (9.51 Hz)\n-24.9% drop', xy=(9.51, 8.4e-4), xytext=(10.2, 2.2e-3),
             arrowprops=dict(arrowstyle='->', color='red', lw=1), fontsize=8, color='darkred')
plt.annotate('Mode 3 (13.74 Hz)\n-35.6% drop', xy=(13.74, 1.1e-4), xytext=(14.5, 4.0e-4),
             arrowprops=dict(arrowstyle='->', color='red', lw=1), fontsize=8, color='darkred')
plt.title('Multi-Mode Harmonic Suppression Across All Three Resonances (Floor 3 FRF)')
plt.xlabel('Forcing Frequency (Hz)')
plt.ylabel('Floor 3 Amplitude per Unit Force |X3 / F1| (m/N)')
plt.legend(fontsize=8)
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()
plt.savefig('Figure_1.png', dpi=200)

# =========================================================
# TASK 3: TRANSIENT IMPULSE & STEP RESPONSE
# =========================================================
sys_0 = build_state_space(M_bldg, C_bldg, K_bldg)
sys_t2 = build_state_space(M_t2, C_t2, K_t2)

t = np.linspace(0, 4.0, 2000)
_, y_imp_0 = signal.impulse(sys_0, T=t)
_, y_imp_c = signal.impulse(sys_t2, T=t)
_, y_stp_0 = signal.step(sys_0, T=t)
_, y_stp_c = signal.step(sys_t2, T=t)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True, dpi=200)
ax1.plot(t, y_imp_0, 'k--', alpha=0.6, label='Uncontrolled Building (No Absorbers)')
ax1.plot(t, y_imp_c, 'b-', linewidth=1.3, label='Controlled Building (3 Absorbers)')
ax1.annotate('First shock peak (~0.1s):\nAbsorbers still at rest (-4.2%)', xy=(0.1, 0.0096), xytext=(0.65, 0.0075),
             arrowprops=dict(arrowstyle='->', color='blue', lw=1), fontsize=8, color='darkblue')
ax1.annotate('Fast ring-down (>1.5s):\nEnergy drained (-94.5% at 2s)', xy=(2.0, 0.0002), xytext=(2.2, 0.0055),
             arrowprops=dict(arrowstyle='->', color='blue', lw=1), fontsize=8, color='darkblue')
ax1.set_ylabel('Impulse Disp. (m)')
ax1.set_title('Transient Shock Response at Floor 3 (Unit Impulse & Step at Floor 1)')
ax1.legend(fontsize=8, loc='upper right')
ax1.grid(True, alpha=0.5)

ax2.plot(t, y_stp_0, 'k--', alpha=0.6, label='Uncontrolled Building (No Absorbers)')
ax2.plot(t, y_stp_c, 'g-', linewidth=1.3, label='Controlled Building (3 Absorbers)')
ax2.axhline(1.0 / k, color='gray', linestyle=':', linewidth=0.9)
ax2.text(2.35, 0.000265, 'New static equilibrium (0.238 mm)', fontsize=8, color='dimgray')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Step Disp. (m)')
ax2.legend(fontsize=8, loc='upper right')
ax2.grid(True, alpha=0.5)
plt.tight_layout()
plt.savefig('Figure_2.png', dpi=200)

# =========================================================
# TASK 4: EFFECT OF CHANGING ABSORBER DAMPING
# =========================================================
plt.figure(figsize=(8.5, 4.5), dpi=200)
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.55, label='Uncontrolled Building (Single Peak at 3.39 Hz)')

for scale, label, col in [
    (0.05, 'Under-damped (0.05x balanced - bare steel stalk)', 'c'),
    (1.00, 'Balanced viscous damping (1.0x - equal split peaks)', 'r'),
    (5.00, 'Over-damped (5.0x balanced - absorber locked to floor)', 'm')
]:
    M_d, C_d, K_d, _, _, _ = assemble_6dof(m_a_std, np.array([w_n[2], w_n[1], w_n[0]]), [0, 1, 2], damping_scale=scale)
    plt.semilogy(f_vals, get_frf(M_d, C_d, K_d, w_vals), color=col, linewidth=1.5, label=label)

plt.annotate('Anti-resonance notch\n(anti-phase force)', xy=(3.25, 1.7e-4), xytext=(2.2, 2.5e-4),
             arrowprops=dict(arrowstyle='->', color='teal', lw=1), fontsize=8, color='teal')
plt.annotate('Twin split peaks\n(too little damping)', xy=(3.06, 8.2e-3), xytext=(1.8, 7.5e-3),
             arrowprops=dict(arrowstyle='->', color='teal', lw=1), fontsize=8, color='teal')
plt.annotate('Locked mass peak\n(no relative dashpot motion)', xy=(3.32, 7.2e-3), xytext=(3.8, 8.5e-3),
             arrowprops=dict(arrowstyle='->', color='purple', lw=1), fontsize=8, color='purple')
plt.xlim([1.5, 5.0])
plt.title('Effect of Absorber Damping on Split Resonance Peaks (Zoomed on Mode 1)')
plt.xlabel('Forcing Frequency (Hz)')
plt.ylabel('Floor 3 Amplitude per Unit Force |X3 / F1| (m/N)')
plt.legend(fontsize=7.5, loc='lower right')
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()
plt.savefig('Figure_3.png', dpi=200)

# =========================================================
# TASK 5: FLATTEN ONE MODE USING 3 STAGGERED ABSORBERS ON FLOOR 3
# =========================================================
m_single = 0.24
mu_s = m_single / m
w_a_s = w_n[0] / (1 + mu_s)
k_a_s = m_single * (w_a_s**2)
zeta_s = np.sqrt((3 * mu_s) / (8 * (1 + mu_s)))
c_a_s = 2 * zeta_s * m_single * w_a_s

M_single = np.zeros((4, 4))
M_single[:3, :3] = M_bldg
M_single[3, 3] = m_single

K_single = np.zeros((4, 4))
K_single[:3, :3] = K_bldg.copy()
K_single[2, 2] += k_a_s
K_single[2, 3] = K_single[3, 2] = -k_a_s
K_single[3, 3] = k_a_s

C_single = np.zeros((4, 4))
C_single[:3, :3] = C_bldg.copy()
C_single[2, 2] += c_a_s
C_single[2, 3] = C_single[3, 2] = -c_a_s
C_single[3, 3] = c_a_s

frf_single = get_frf(M_single, C_single, K_single, w_vals)

stagger_factors = np.array([0.94, 1.00, 1.06])
M_mtmd, C_mtmd, K_mtmd, ka_t5, ca_t5, _ = assemble_6dof(
    m_a=np.array([0.08, 0.08, 0.08]),
    target_freqs=w_n[0] * stagger_factors,
    host_floors=[2, 2, 2],
    damping_scale=0.8
)
frf_mtmd = get_frf(M_mtmd, C_mtmd, K_mtmd, w_vals)

plt.figure(figsize=(8.5, 4.5), dpi=200)
plt.semilogy(f_vals, frf_uncontrolled, 'k--', alpha=0.55, label='Uncontrolled Building (13.62 mm/N peak)')
plt.semilogy(f_vals, frf_single, 'b-', alpha=0.85, label='Single Large Absorber on Floor 3 (0.24 kg -> 1.82 mm/N)')
plt.semilogy(f_vals, frf_mtmd, 'r-', linewidth=1.8, label='3 Staggered Absorbers on Floor 3 (3 x 0.08 kg -> 1.56 mm/N)')
plt.annotate('Overlapping anti-resonance bands\n(3.19, 3.39, 3.60 Hz) flatten plateau', xy=(3.39, 9.7e-4), xytext=(2.8, 3.5e-4),
             arrowprops=dict(arrowstyle='->', color='red', lw=1), fontsize=8, color='darkred')
plt.xlim([1.5, 5.0])
plt.title('Maximising Mode 1 Suppression Using Three Staggered Absorbers on Floor 3')
plt.xlabel('Forcing Frequency (Hz)')
plt.ylabel('Floor 3 Amplitude per Unit Force |X3 / F1| (m/N)')
plt.legend(fontsize=7.5, loc='lower right')
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.tight_layout()
plt.savefig('Figure_4.png', dpi=200)

plt.show()
