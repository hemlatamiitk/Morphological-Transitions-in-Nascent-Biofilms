"""
Alpha_eff for steady state S*

"""
import numpy as np
import matplotlib.pyplot as plt


k_g =0.55 #np.log(2) / 1.0     # Growth rate [1/hr] (doubling time tau = 1.0 hr)
chi_vals = np.linspace(0.0, 3.0, 400)         # Active alignment coupling
alpha_vals = np.linspace(0.0, 3.0, 400)       # Hydration disordering susceptibility
Chi, Alpha = np.meshgrid(chi_vals, alpha_vals)

# Net effective drive: r_eff = chi * k_g - alpha_eff
r_eff = Chi * k_g - Alpha
beta_0 = Chi * k_g      # Landau saturation coefficient
# Steady-state scalar order parameter S*
# Safe evaluation using np.maximum to prevent negative roots and RuntimeWarnings
r_eff_clipped = np.maximum(0.0, r_eff / beta_0)
S_steady = np.sqrt(r_eff_clipped)
S_steady = np.clip(S_steady, 0.0, 1.0)        # Physical bound S in [0, 1]


plt.figure(figsize=(7, 5.5), dpi=300)

heatmap = plt.pcolormesh(Chi, Alpha, S_steady, cmap='viridis', shading='auto', vmin=0.0, vmax=1.0)
cbar = plt.colorbar(heatmap, pad=0.03)
cbar.set_label(r'Scalar Nematic Order Parameter $S$', fontsize=12)

# Theoretical Bifurcation Line: alpha_eff = chi * k_g
plt.plot(chi_vals, chi_vals * k_g, 'r--', lw=2.2)


# plt.text(0.5, 2.2, 'Melted Phase\n($S = 0$, Isotropic)', color='white', fontsize=12, fontweight='bold', ha='center')
# plt.text(2.2, 0.4, 'Ordered Phase\n($S > 0$, Nematic)', color='white', fontsize=12, fontweight='bold', ha='center')

plt.xlabel(r'Active Alignment Coupling $\chi$', fontsize=12)
plt.ylabel(r'Hydration Disordering Rate $\alpha_{\rm eff}$ [hr$^{-1}$]', fontsize=12)
plt.title(r'Phase Diagram in $(\chi, \alpha_{\rm eff})$ Plane at Fixed $k_{\rm g}$', fontsize=13, pad=10)
#plt.legend(frameon=True, facecolor='white', framealpha=0.85, loc='upper left', fontsize=10)

plt.xlim(0, 3.0)
plt.ylim(0, 3.0)
plt.tight_layout()
plt.show()
