import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

mpl.rcParams.update({
    "figure.dpi": 300,
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 6,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "mathtext.default": "regular",
})

def concordance_cc(y_true, y_pred):
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    return (2 * cov) / (var_true + var_pred + (mean_true - mean_pred) ** 2)

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))

def main():
    if len(sys.argv) < 4:
        print("Usage: python script.py dos.dat experimental_data.csv simulated_capacitance.csv")
        sys.exit(1)

    dos_file = sys.argv[1]
    exp_file = sys.argv[2]
    sim_file = sys.argv[3]

    data = np.loadtxt(dos_file)
    V_lim = 2.0
    x, y, dy = data[:, 0], data[:, 1], data[:, 2]
    mask = np.where(x < V_lim)
    x, y, dy = x[mask], y[mask], dy[mask]

    exp_data = np.genfromtxt(exp_file, delimiter=",", names=True, dtype=None, encoding=None)
    labels_exp = exp_data["label"]

    C_exp = exp_data["C"].copy()
    C_exp_err = exp_data["C_err"].copy()
    Source = exp_data["Source"]
    mask = (exp_data["C_err"] == 0) & (exp_data["Mobility_err"] != 0) & (exp_data["MuC_err"] != 0) & (Source != 1)
    
    C_exp[mask] = exp_data["MuC"][mask] / exp_data["Mobility"][mask]
    C_exp_err[mask] = C_exp[mask] * np.sqrt(
        (exp_data["MuC_err"][mask] / exp_data["MuC"][mask])**2
        + (exp_data["Mobility_err"][mask] / exp_data["Mobility"][mask])**2
    )
    

    sim_data = np.genfromtxt(sim_file, delimiter=",", names=True, dtype=None, encoding=None)
    labels_sim = sim_data["label"]
    C_sim = sim_data["C"]
    C_sim_err = 4*sim_data["C_err"]

    label_to_idx_sim = {label: i for i, label in enumerate(labels_sim)}
    C_sim_list, C_sim_err_list, C_exp_list, C_exp_err_list, Source_list = [], [], [], [], []
    for i, label in enumerate(labels_exp):
        if label in label_to_idx_sim:
            idx = label_to_idx_sim[label]
            C_sim_list.append(C_sim[idx])
            C_sim_err_list.append(C_sim_err[idx])
            C_exp_list.append(C_exp[i])
            C_exp_err_list.append(C_exp_err[i])
            Source_list.append(Source[i])
        else:
            print(f"Warning: Skipping experimental label '{label}' (no match in simulated data).")

    C_exp = np.array(C_exp_list)
    C_exp_err = np.array(C_exp_err_list)
    C_sim = np.array(C_sim_list)
    C_sim_err = np.array(C_sim_err_list)
    Source = np.array(Source_list)

    fig, axes = plt.subplots(2, 1, figsize=(3.25, 5))

    ax = axes[0]
    ax.plot(x, y, color="black", linewidth=1.5)
    ax.fill_between(x, y - 5*dy, y + 5*dy, linewidth=1.5, color="firebrick", alpha=0.35, label="Uncertainty")
    ax.set_xlabel(r"$-\mu_c~(Volts)$")
    ax.set_ylabel(r"$Simulated~C^{*}(\mu_c)~(F~cm^{-3})$")
    ax.minorticks_on()
    ax.tick_params(which='both', top=True, right=True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(True)
    ax.legend(frameon=False, handlelength=1.6, fontsize=8)

    ax = axes[1]
    LOG=True
    if LOG==True:
        ax.set_xscale('log', nonpositive='clip')
        ax.set_yscale('log', nonpositive='clip')
        lims = [60, 2.0 * max(np.max(C_exp + C_exp_err), np.max(C_sim + C_sim_err))]
        ax.plot(lims, lims, "--", color="firebrick")
    else:
        lims = [0, 1.1 * max(np.max(C_exp + C_exp_err), np.max(C_sim + C_sim_err))]
        ax.plot(lims, lims, "--", color="firebrick")

    styles = {
        0: dict(fmt="o", color="white", markeredgecolor="black", ecolor="black",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="Literature"),
        1: dict(fmt="o", color="white", markeredgecolor="black", ecolor="black",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="In-house"),
        2: dict(fmt="^", color="white", markeredgecolor="red", ecolor="red",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="R.K. Hallani et al."),
        3: dict(fmt="v", color="white", markeredgecolor="navy", ecolor="navy",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="M. Moser et al."),
        4: dict(fmt="D", color="white", markeredgecolor="purple", ecolor="purple",
                markersize=1.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="B. D. Paulsen et al."),
        5: dict(fmt="P", color="white", markeredgecolor="green", ecolor="green",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="S. Griggs et al."),
        6: dict(fmt="v", color="white", markeredgecolor="navy", ecolor="navy",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5), # Moser as well 
        7: dict(fmt="s", color="white", markeredgecolor="blue", ecolor="blue",
                markersize=1.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="L. Lan, J. Chen, et al."),
        8: dict(fmt="X", color="white", markeredgecolor="orange", ecolor="orange",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="R. Halaksa, J. H. Kim et al."),
        9: dict(fmt="h", color="white", markeredgecolor="darkred", ecolor="darkred",
                markersize=2, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                label="S. Cong et al."),
        10: dict(fmt="*", color="white", markeredgecolor="darkblue", ecolor="darkblue",
                 markersize=2.5, capsize=1.5, elinewidth=0.5, markeredgewidth=0.5,
                 label="H. Liao et al."),
    }
    order = [1, 3,8,7, 4, 2, 10, 6 , 9, 5]

    for i in order:
        mask = Source == i
        if mask.any():
            ax.errorbar(
                C_exp[mask], C_sim[mask],
                xerr=C_exp_err[mask], yerr=C_sim_err[mask],
                **styles[i]
            )
    
    r_val, _ = pearsonr(C_exp, C_sim)
    r2_val = r_val**2
    ccc_val = concordance_cc(C_exp, C_sim)
    r_val_log, _ = pearsonr(np.log(C_exp), np.log(C_sim))
    r2_val_log = r_val_log**2
    ccc_val_log = concordance_cc(np.log(C_exp), np.log(C_sim))
    mape_val_log = 100*mape(np.log(C_exp), np.log(C_sim))


    metrics_text = f"$r^2$_log = ${r2_val_log:.2f}$\nCCC_log = ${ccc_val_log:.2f}$\n mape_log: ${mape_val_log:.2f}$"
    #metrics_text = f"$r^2 = {r2_val:.2f}$\nCCC = {ccc_val:.2f}\nr^2_log={r2_val_log:.2f}\nCCC_log = {ccc_val_log:.2f}"
    metrics_legend = ax.legend(
        [plt.Line2D([0], [0], color="none")],
        [metrics_text],
        loc="lower right",
        frameon=False,
        handlelength=0,
        fontsize=7,
    )
    plt.setp(metrics_legend.get_texts(), ha="right")
    ax.add_artist(metrics_legend)


    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"$Experiment~C^{*}~(F~cm^{-3})$")
    ax.set_ylabel(r"$Simulated~C^{*}~(F~cm^{-3})$")
    ax.minorticks_on()
    ax.tick_params(which='both', top=True, right=True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(True)
    ax.legend(frameon=False, handlelength=1.6, loc="upper left")

    fig.tight_layout()
    plt.savefig("capacitance.pdf")

if __name__ == "__main__":
    main()
