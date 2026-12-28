import numpy as np
from diffusion_model import (integrate,  plot_results, k_space, initial_condition, rhs, apply_bc)

k, dlnk = k_space(1e-3, 1, 100)
n_k = initial_condition(1.0*k[0]**(2/3), k, -2/3) 

n_left_fix = n_k[:6].copy() 

ln_k = np.log(k)

print("\n")
print("************************* Starting the simulation ************************* ")

tsv, nsv = integrate(rhs, n_k, (0.0, 0.1),  1e-6, k, n_left_fix, dlnk)

plot_results(tsv, nsv, n_snap = 7, k = k, save_path = "outputs/Diffusion_model_results.png", show = False)

p_final = np.gradient(np.log(np.maximum(nsv[-1], 1e-30)), ln_k)
p_final = np.mean(p_final[135:165])

print("errore relativo sull'ultimo esponente di power law: ", np.abs(p_final + 5/6))

print("************************* Simulation completed *************************** ")
print("\n")