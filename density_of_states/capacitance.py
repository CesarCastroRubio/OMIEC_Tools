import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson


def extract_dos(filename):
    """Return energy grid, DOS, and DOS sigma (may be zeros if not provided)."""
    data = np.loadtxt(filename)
    ncol = data.shape[1]
    if ncol == 2:
        E, g = data[:, 0], data[:, 1]
        g_sigma = np.zeros_like(g)
    else:
        E, g, g_sigma = data[:, 0], data[:, 1], data[:, 2]
    return E, g, g_sigma


def slice_window(E, g, g_sigma, e_min, e_max=0.0):
    mask = (E >= e_min) & (E <= e_max)
    if g_sigma is None:
        return E[mask], g[mask], None
    return E[mask], g[mask], g_sigma[mask]


def fermi_derivative(E, mu, T=300.0):
    e = 1.602176634e-19
    kT = 8.617333262e-5 * T
    return 1.0 / (2.0 * e * kT * (1.0 + np.cosh((E - mu) / kT)))

def capacitance(E, g, mu, volume_cm3, T=300.0):
    df = fermi_derivative(E, mu, T)
    integral = simpson(g * df)*(E[1]-E[0])
    e = 1.602176634e-19
    return e ** 2 * integral / volume_cm3

def plot_C(E_int, g_int, g_sigma_int, volume_ang3, emin_plot, filename):
    mu_grid = np.linspace(emin_plot, 0.0, 1000)

    C_mean = np.array([
        capacitance(E_int, g_int, mu, volume_ang3 * 1e-24) for mu in mu_grid
    ])

    if g_sigma_int is not None:
        g_upper = g_int + g_sigma_int
        C_upper = np.array([
            capacitance(E_int, g_upper, mu, volume_ang3 * 1e-24) for mu in mu_grid
        ])
        C_unc = C_upper - C_mean
    else:
        C_unc = np.zeros_like(C_mean)

    # plot
    #plt.figure()
    #if g_sigma_int is not None:
        #plt.fill_between(mu_grid, C_mean - C_unc, C_mean + C_unc, alpha=0.25)
    #plt.plot(mu_grid, C_mean, linewidth=2)
    #plt.xlabel('μ (eV)')
    #plt.ylabel('C (F cm$^{-3}$)')
    #plt.xlim(emin_plot, 0.0)
    #plt.tight_layout()

    # save
    np.savetxt(
        f"capacitance.dat",
        np.column_stack((-mu_grid, C_mean, C_unc)),
        fmt='%.6f',
        header='mu(eV)  C(F/cm^3)  C_unc(F/cm^3)'
    )
    #plt.show()


def threshold_voltage(E_plot, g_plot, volume, threshold=1.0):
    idx = np.where(g_plot/volume > threshold/40000)[0]
    if idx.size == 0:
        return None
    return E_plot[idx.max()]


def main():
    if len(sys.argv) < 3:
        print('Usage: python capacitance_nofit.py dos.dat volume_Å3 [unused_n] [emin] [Vprobe]')
        sys.exit(1)

    filename = sys.argv[1]
    volume_ang3 = float(sys.argv[2])

    # default user‑visible cutoff and probe voltage
    emin_plot = -3.0
    vprobe = -0.5
    BUFFER_E = 0.5 #eV
    v_ref= -4.25

    if len(sys.argv) >= 4:
        fermi_level = float(sys.argv[3])
    if len(sys.argv) >= 5:
        emin_plot = float(sys.argv[4])
    if len(sys.argv) >= 7:
        v_ref = float(sys.argv[6])
    if len(sys.argv) >= 6:
        vprobe = float(sys.argv[5])+((v_ref)-(fermi_level)) #float(sys.argv[5]) = v_off

    # load data
    E, g, g_sigma = extract_dos(filename)

    # slices for plotting (user range) and for integration (buffer‑extended)
    E_int, g_int, g_sigma_int = slice_window(E, g, g_sigma, emin_plot - BUFFER_E, BUFFER_E)
    E_plot, g_plot, _ = slice_window(E, g, g_sigma, emin_plot)

    if E_plot.size == 0:
        print('Energy window contains no data within plotting range.')
        sys.exit(1)

    # threshold voltage within plotting window
    v_th = threshold_voltage(E_plot, g_plot, volume_ang3)
    if v_th is None:
        print('DOS never exceeds threshold of 1. Cannot determine threshold voltage.')
        sys.exit(1)

    # capacitance and uncertainty using buffer‑extended integration window
    print(f'{v_th:.5f}')
    if len(sys.argv) >= 8:
        v_th = v_th*float(sys.argv[7])

    C_mean = capacitance(E_int, g_int, v_th + vprobe, volume_ang3 * 1e-24)
    C_upper = capacitance(E_int, g_int + g_sigma_int, v_th + vprobe, volume_ang3 * 1e-24)
    C_unc = C_upper - C_mean
    print(f'{C_mean:.2f} {C_unc:.2f}')

    # plot and save based on user range
    plot_C(E_int, g_int, g_sigma_int, volume_ang3, emin_plot, filename)

if __name__ == '__main__':
    main()
