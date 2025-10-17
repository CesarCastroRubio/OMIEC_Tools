import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "figure.dpi": 300,
    "figure.figsize": (3.5, 2.6),
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "mathtext.default": "regular",
})

def main():
    if len(sys.argv) < 2:
        print("Usage: python script.py dos.dat")
        sys.exit(1)

    filename = sys.argv[1]
    data = np.loadtxt(filename)
    x, y, dy = data[:,0], data[:,1], data[:,2]

    fig, ax = plt.subplots()
    ax.plot(x, y, color="black", linewidth=0.8, label="DOS")
    ax.fill_between(x, y - dy, y + dy, color="red", alpha=0.5, label="Uncertainty")

    ax.set_xlabel(r"$E-E_f~(eV)$")
    ax.set_ylabel(r"$Density~of~States~(a.u.)$")
    ax.minorticks_on()
    ax.tick_params(which='both', top=True, right=True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(True)
    ax.legend(frameon=False, handlelength=1.6)

    fig.tight_layout()
    plt.savefig("dos.pdf")

if __name__ == "__main__":
    main()
