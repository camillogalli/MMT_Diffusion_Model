import numpy as np
import matplotlib.pyplot as plt

def k_space(k_min, k_max, n_points):

    k = np.exp(np.linspace(np.log(k_min), np.log(k_max), n_points))
    dlnk = np.log(k[1]) - np.log(k[0])
    return k, dlnk

def initial_condition(A, k, p):

    return A * (k**(p))

def initial_condition_gaussian(A, k, k0, eps, sigma_ln, p):

    return A * (k**p) * (1 + eps * np.exp(-(np.log(k) - np.log(k0))**2 / (2 * sigma_ln**2)))

def dndk_upwind(n, k, dlnk):

    dn_dlnk = np.zeros_like(n)
    dn_dlnk[1:] = (n[1:] - n[:-1]) / dlnk

    return dn_dlnk/k

def d2ndk2_center(n, k, dlnk):

    M = np.zeros_like(n)
    M[1:-1] = (n[2:]-n[:-2]) / (2*dlnk)
    d2n_dlnk2 = np.zeros_like(n)
    d2n_dlnk2[1:-1] = (n[2:] - 2 * n[1:-1] + n[:-2]) / dlnk ** 2

    return (d2n_dlnk2 - M) / (k**2)

def spectral_slope(n, k, dlnk):
    dndk = dndk_upwind(n, k, dlnk)

    p = k * (dndk/n)

    return p

def apply_bc(n, k, n_left_fix, buf_left = 6, buf_right = 6, fit_points = 2):

    n = np.maximum(n.copy(), 1e-30)

    n[:buf_left] = n_left_fix

    idx_fit = slice(-(buf_right + fit_points), -buf_right)
    log_k_fit = np.log(k[idx_fit])
    log_n_fit = np.log(n[idx_fit])

    slope, intercept = np.polyfit(log_k_fit, log_n_fit, 1)
    
    log_k_tail = np.log(k[-buf_right:])
    n[-buf_right:] = np.exp(slope * log_k_tail + intercept)

    return n

def rhs(t, n_k, k, dlnk, n_left_fix):

    I = -4
    n_k = apply_bc(n_k, k, n_left_fix, buf_left = 6, buf_right = 6, fit_points = 4)
    p = spectral_slope(n_k, k, dlnk)

    R_k = (-(9/2) * I * k**(5/2) * n_k**3 ) * (2 * p**2 + p)

    dR_dk = dndk_upwind(R_k, k, dlnk)

    F_k = -2 * k**(1/2) * dR_dk
    
    omega_k = k**(1/2)

    dndt = F_k*omega_k + R_k
    dndt[:6] = 0.0
    return dndt

def crank_nicolson_step(rhs, t, n_k, dt, k, n_left_fix, dlnk , n_iter = 4):
    f_n = rhs(t, n_k, k, dlnk, n_left_fix)             

    n_next = n_k + dt * f_n                    

    for _ in range(n_iter):
        f_next = rhs(t + dt, n_next, k, dlnk, n_left_fix)  
        n_next = n_k + (dt/2) * (f_n + f_next)  

    return n_next

def integrate(rhs, n0, t_span, dt, k, n_left_fix, dlnk ):
    t0, tf = t_span
    n_step = int(np.ceil((tf-t0)/dt))

    t = t0
    n = n0.copy()

    ts = [t]
    ns = [n.copy()]

    for _ in range(n_step):
        n = crank_nicolson_step(rhs, t, n, dt, k, n_left_fix, dlnk, n_iter = 4)
        n = apply_bc(n, k, n_left_fix, buf_left=6, buf_right=6, fit_points=4)

        n = np.maximum(n, 1e-20)

        t += dt
        ts.append(t)
        ns.append(n.copy())

    return np.array(ts), np.array(ns)

def plot_results(ts, ns, n_snap, k, save_path = None, show = True):

    n_snapshots = n_snap
    n_kz = initial_condition(1.0*k[0]**(5/6), k, -5/6)
    n_kz_a = initial_condition(1*k[0]**(2/3), k, -2/3)
    
    idx = np.linspace(0, len(ts) - 1, n_snapshots).astype(int)
    colors = plt.cm.viridis(np.linspace(0, 1, n_snapshots))

    fig, ax = plt.subplots(figsize=(12,6))
    for i, j in enumerate(idx):
        t = ts[j]
        ax.plot(k, ns[j], color=colors[i], label=f"t = {ts[j]:.2e}")
    ax.plot(k, n_kz, color = "black", label = "Kolmogorov - Zakharov Solution, Energy", ls = "--")
    ax.plot(k, n_kz_a, color = "grey", label = "Kolmogorov - Zakharov Solution, Action", ls = "--")

    ax.set_title("Numerical integration of MMT differential model")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel(r"$n_k$")
    ax.legend(loc= "lower left")
    ax.grid(True, which="both", ls="--", lw=0.4)

    if save_path:
        plt.savefig(save_path, dpi = 150)
    if show:
        plt.show()
    plt.close()