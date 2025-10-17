import pandas as pd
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
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "mathtext.default": "regular",
})

scale=2
styles = {
    0: dict(fmt="o", color="white", markeredgecolor="black", ecolor="black",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="Literature"),
    1: dict(fmt="o", color="white", markeredgecolor="black", ecolor="black",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="In-house"),
    2: dict(fmt="^", color="white", markeredgecolor="red", ecolor="red",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="R.K. Hallani et al."),
    3: dict(fmt="v", color="white", markeredgecolor="navy", ecolor="navy",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="M. Moser et al."),
    4: dict(fmt="D", color="white", markeredgecolor="purple", ecolor="purple",
            markersize=scale*1.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="B. D. Paulsen et al."),
    5: dict(fmt="P", color="white", markeredgecolor="green", ecolor="green",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="S. Griggs et al."),
    6: dict(fmt="v", color="white", markeredgecolor="navy", ecolor="navy",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5),
    7: dict(fmt="s", color="white", markeredgecolor="blue", ecolor="blue",
            markersize=scale*1.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="L. Lan, J. Chen, et al."),
    8: dict(fmt="X", color="white", markeredgecolor="orange", ecolor="orange",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="R. Halaksa et al."),
    9: dict(fmt="h", color="white", markeredgecolor="darkred", ecolor="darkred",
            markersize=scale*2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
            label="S. Cong et al."),
    10: dict(fmt="*", color="white", markeredgecolor="darkblue", ecolor="darkblue",
             markersize=scale*2.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
             label="H. Liao et al."),
}

order = [1, 3, 4, 7, 2, 10, 6, 8, 9, 5]

def main():
    filename = "../../data/experimental_data/simulated_features.csv"
    df = pd.read_csv(filename)

    cap = df["Exp. C*"] / 1000
    mob = df["Exp. μ"]
    source = df["Source"]

    fig, ax = plt.subplots()

    for i in order:
        mask = source == i
        if mask.any():
            ax.errorbar(
                mob[mask], cap[mask],
                xerr=None, yerr=None,  # placeholders if no error columns available
                **styles[i]
           )
    mob_sorted = np.linspace(min(0.001*mob), max(mob), 220)
    ref_curve = (min(mob) / (0.25 * (mob_sorted-0.1)))**0.5 + 0.15
    ax.plot(mob_sorted, ref_curve, "--", color="firebrick", linewidth=1)
    ax.set_xlabel(r"Experimental $\mu~(cm^{2} V^{-1} s^{-1})$")
    ax.set_ylabel(r"Experimental $C~(F/cm^{3}) \cdot 10^{-3}$")
    ax.minorticks_on()
    ax.tick_params(which='both', top=True, right=True)

    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    fig.tight_layout()
    plt.savefig("pareto.pdf")

if __name__ == "__main__":
    main()
