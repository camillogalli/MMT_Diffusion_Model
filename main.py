import numpy as np
from diffusion_model import (integrate,  plot_results, k_space, initial_condition, rhs, initial_condition_gaussian)

k, dlnk = k_space(1e-3, 1, 100)
k0 = k[25]
n_k = initial_condition(1.0*k[0]**(0.77), k, -0.77)
n_k_gaus = initial_condition_gaussian(1.0*k[0]**(5/6), k, k0, 0.6, 0.3, -5/6) 

n_left_fix = n_k[:6].copy() 
n_left_fix_g = n_k_gaus[:6].copy()

ln_k = np.log(k)

print("\n")
print("************************* Starting the simulation ************************* ")

ts, ns = integrate(rhs, n_k, (0.0, 1),  1e-6, k, n_left_fix, dlnk)
tsg, nsg = integrate(rhs, n_k_gaus, (0.0, 1),  1e-6, k, n_left_fix_g, dlnk)

plot_results(ts, ns, n_snap = 7, k = k, save_path = "outputs/Diffusion_model_results.png", show = False)
plot_results(tsg, nsg, n_snap = 7, k = k, save_path = "outputs/Diffusion_model_results_gaussian_bump.png", show = False)

p_final = np.gradient(np.log(np.maximum(ns[-1], 1e-30)), ln_k)
p_final = np.mean(p_final[35:65])

print("errore relativo sull'ultimo esponente di power law: ", np.abs(p_final + 5/6))

print("************************* Simulation completed *************************** ")
print("\n")