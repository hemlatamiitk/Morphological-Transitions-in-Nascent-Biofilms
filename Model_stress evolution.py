"""
Biofilm Morphogenesis Model for stress evolution.


"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

k_g = 0.55        # Growth rate [1/hr] (doubling time tau = 1.25 hr)
E_2D = 80.0       # 2D Monolayer elastic modulus [kPa]
    
chi = 1.5         # Nematic alignment coupling constant
sigma_y = 100.0    # Buckling yield stress [kPa], 40 for soft/ change according to the substrate
n_flow = 0.4      # Flow index n in (0.3, 0.5)
Gamma_perp = 1.0    # Out-of-plane extrusion mobility
Gamma_par = 1.0     # In-plane plastic relaxation rate
beta_0 = chi * k_g   # Steric saturation for S
# ==========================================
# Dynamical System Definition
# ==========================================

def colony_dynamics(t, y, substrate_type):
    S, sigma, A_prep = y
    S = np.clip(S, 0.0, 1.0)
    A_perp = np.clip(A_prep, 0.0, np.inf)

    # Hydration Layer Evolution
    if substrate_type == 'soft':
        H = 1.0 + 0.0625 * t
        alpha_eff = 1.0 * H
    else:
        H = max(0.05, 1.0 - 0.044 * t)
        alpha_eff = 0.2 * H

    dS_dt = (chi * k_g - alpha_eff) * S - beta_0 * (S**3)

    # In-plane Relaxation
    R_par = Gamma_par * H * (1.0 - S**2) * sigma

    # Out-of-plane Relaxation
    if sigma > sigma_y:
        overstress = (sigma - sigma_y) / sigma_y
        R_perp = Gamma_perp * (overstress**(1.0 / n_flow))
    else:
        R_perp = 0.0

    dA_perp_dt = R_perp

    # Net Stress Evolution
    dsigma_dt = E_2D * k_g - R_par - R_perp

    return [dS_dt, dsigma_dt, dA_perp_dt]


# ==========================================
# Compute Relaxation Rates
# ==========================================

def compute_relaxation(sol, substrate_type):
    t = sol.t
    S = sol.y[0]
    sigma = sol.y[1]
    A_perp = sol.y[2]

    if substrate_type == "soft":
        H = 1.0 + 0.0625 * t
    else:
        H = np.maximum(0.05, 1.0 - 0.044 * t)

    R_par = Gamma_par * H * (1.0 - S**2) * sigma
    R_perp = np.zeros_like(sigma)

    active = sigma > sigma_y
    R_perp[active] = Gamma_perp * ((sigma[active] - sigma_y) / sigma_y)**(1.0 / n_flow)

    return R_par, R_perp, A_perp


# ==========================================
# Numerical Solution
# ==========================================

t_span = (0.0, 15.0)
t_eval = np.linspace(t_span[0], t_span[1], 1000)

initial_state = [0.85, 5.0,0]

# Soft Substrate
sol_soft = solve_ivp(colony_dynamics, t_span, initial_state, args=('soft',), t_eval=t_eval, method='RK45')
R_par_soft, R_perp_soft, A_perp_soft = compute_relaxation(sol_soft, 'soft')

# Stiff Substrate
sol_stiff = solve_ivp(colony_dynamics, t_span, initial_state, args=('stiff',), t_eval=t_eval, method='RK45')
R_par_stiff, R_perp_stiff, A_perp_stiff = compute_relaxation(sol_stiff, 'stiff')


# ==========================================
# Theoretical Gamma Plot
# ==========================================

p_over_n_vals = np.linspace(-0.5, 0.45, 200)
beta_theory_vals = 1.0 / (1.0 / 2 - p_over_n_vals)

plt.figure(figsize=(7, 5))
plt.plot(p_over_n_vals, beta_theory_vals, "o")
plt.ylabel(r"Theoretical gamma $\gamma_{Th} = 1/(1/2-p/n)$", fontsize=12)
plt.xlabel("p/n", fontsize=12)
plt.tight_layout()
plt.show()


# ==========================================
# Relaxation Rate Plots
# ==========================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

ax1.plot(sol_soft.t, R_par_soft, 'b-', lw=2.2, label='Soft: R_parallel')
ax1.plot(sol_soft.t, R_perp_soft, 'r--', lw=2.2, label='Soft: R_perp')
ax1.set_ylabel(r"Relaxation stress")
ax1.set_xlabel(r"Time $t/\tau$")
ax1.legend(frameon=False)

ax2.plot(sol_stiff.t, R_par_stiff, 'b-', lw=2.2, label='Stiff: R_parallel')
ax2.plot(sol_stiff.t, R_perp_stiff, 'r--', lw=2.2, label='Stiff: R_perp')
ax2.set_ylabel(r"Relaxation stress")
ax2.set_xlabel(r"Time $t/\tau$")
ax2.legend(frameon=False)

plt.tight_layout()
plt.show()

sigma_soft = sol_soft.y[1]
sigma_stiff =  sol_stiff.y[1]
# ==========================================
# Nematic Order and Stress Evolution
# ==========================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

# Panel 1: Order Parameter S(t)
ax1.plot(sol_soft.t, sol_soft.y[0], 'b-', lw=2.2, label='Soft (Expanding halo)')
ax1.plot(sol_stiff.t, sol_stiff.y[0], 'r--', lw=2.2, label='Stiff (Depleting halo)')
ax1.set_ylabel(r'Nematic Order Parameter $S(t)$', fontsize=12)
ax1.set_xlabel(r'Time $t/\tau$', fontsize=12)
ax1.set_ylim(-0.05, 1.05)
ax1.axhline(0, color='gray', lw=0.8, ls=':')
ax1.legend(frameon=False, loc='best')
ax1.set_title('In-plane Nematic Melting vs. Retention', fontsize=12)

# Panel 2: Compressive Stress sigma(t)
ax2.plot(sol_soft.t, sol_soft.y[1], 'b-', lw=2.2, label='Soft Substrate')
ax2.plot(sol_stiff.t, sol_stiff.y[1], 'r--', lw=2.2, label='Stiff Substrate')
ax2.axhline(sigma_y, color='k', ls='--', lw=1.2, label=r'Yield Stress $\sigma_y$')

# Identify transition onset times
idx_yield_soft = np.where(sol_soft.y[1] >= sigma_y)[0]
idx_yield_stiff = np.where(sol_stiff.y[1] >= sigma_y)[0]

if len(idx_yield_stiff) > 0:
    t_trans_stiff = sol_stiff.t[idx_yield_stiff[0]]
    ax2.plot(t_trans_stiff, sigma_y, 'ro', ms=7)
    ax2.annotate(r'$t_{\rm trans}^{\rm stiff}$', xy=(t_trans_stiff, sigma_y), xytext=(t_trans_stiff - 1.2, sigma_y + 15), arrowprops=dict(arrowstyle="->", color='r', lw=1.2))

if len(idx_yield_soft) > 0:
    t_trans_soft = sol_soft.t[idx_yield_soft[0]]
    ax2.plot(t_trans_soft, sigma_y, 'bo', ms=7)
    ax2.annotate(r'$t_{\rm trans}^{\rm soft}$', xy=(t_trans_soft, sigma_y), xytext=(t_trans_soft + 0.4, sigma_y - 25), arrowprops=dict(arrowstyle="->", color='b', lw=1.2))

ax2.set_ylabel(r'Compressive Stress $\sigma(t)$ [kPa]', fontsize=12)
ax2.set_xlabel(r'Time $t/\tau$', fontsize=12)
ax2.set_ylim(0, 250)
ax2.legend(frameon=False, loc='lower right')
ax2.set_title(r'Stress Buildup and Delayed Yielding', fontsize=12)

plt.tight_layout()
plt.show()
