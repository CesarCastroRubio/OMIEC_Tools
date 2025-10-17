import argparse
import csv
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

Q_MAX = 0.5

def F(q, p):
    q = np.asarray(q)
    s = p * q / 2
    qm = np.mod(s, 2 * Q_MAX)
    seg = np.floor(s / Q_MAX).astype(int)
    return np.where(seg % 2 == 0, qm, 2 * Q_MAX - qm)

def Bands4(q, E1, E2, t1, sign=1):
    term = 2 * t1**2 + E1**2 - 2 * E1 * E2 + E2**2 + 2 * t1**2 * np.cos(2 * np.pi * q)
    return 0.5 * (E1 + E2 + sign * np.sqrt(term))

def load_bands(path):
    r = np.loadtxt(path)
    return r[:, 0], r[:, 1:]

def find_min_gap(bands, v_idx=-11, c_idx=-10):
    gaps = bands[:, c_idx] - bands[:, v_idx]
    i = int(np.argmin(gaps))
    return float(gaps[i]), i

def fit_four_band(E_q):
    if len(E_q) != 4:
        raise ValueError("Expected 4 bands for the 4-band model")
    e1, e2, e3, e4 = E_q
    if (e1 - e2) < 0 or (e1 - e3) < 0 or (e2 - e4) < 0 or (e3 - e4) < 0:
        raise ValueError("Encountered negative argument under square root")
    t1 = np.sqrt(e1 - e2) * np.sqrt(e1 - e3)
    t2 = np.sqrt(e2 - e4) * np.sqrt(e3 - e4)
    t = (t1 + t2) / 4
    return e1, e2, e3, e4, t1, t2, t

def model_curves(P1, P2, Q_w, E2, E3, T1, T2):
    q1 = np.linspace(0, Q_MAX, 5000)
    q2 = np.linspace(0, Q_MAX, 5000)
    X1 = F(q1, P1) if Q_w == 0 else -F(q1, P1) + Q_MAX
    X2 = F(q2, P2) if Q_w == 0 else -F(q2, P2) + Q_MAX
    Y1 = Bands4(q1, E2, E3, T1, sign=1)
    Y2 = Bands4(q2, E2, E3, T2, sign=-1)
    return X1, Y1, X2, Y2

def plot_fit(q, bands, x1, y1, x2, y2, e_top, e_bot, E_gap, t, out_png, x3=None, y3=None, x4=None, y4=None):
    plt.figure(figsize=(3, 6))
    for i in range(bands.shape[1]):
        plt.plot(q, bands[:, i], linewidth=2, color="black", alpha=1)
    plt.plot(x1, y1, "--", color="red", linewidth=1.5, label="Tight Binding Fit")
    plt.plot(x2, y2, "--", color="red", linewidth=1.5)
    if x3 is not None and y3 is not None:
        plt.plot(x3, y3, "--", color="red", linewidth=1.5)
    if x4 is not None and y4 is not None:
        plt.plot(x4, y4, "--", color="red", linewidth=1.5)
    plt.xlabel("k (2π/a)", fontsize=20)
    plt.ylabel("$E(k)~(eV)$", fontsize=20)
    plt.ylim(e_bot - 1, np.round(e_top + E_gap + t + 0.5))
    plt.xlim(-1e-6, Q_MAX + 1e-6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)

def get_smiles_from_dft_sub():
    path = Path("dft_sub.sh")
    if not path.exists():
        return ""
    for line in path.open():
        if "smiles" in line:
            m = re.search(r'"([^"]+)"', line)
            if m:
                return m.group(1).strip()
    return ""

def write_csv_all(csv_path, smiles, E_gap, energies, t_vals, t_avg):
    csv_path = Path(csv_path)
    header = ["SMILES","e_gap","HOMO","LUMO","e2","e3","e4","e5","e6","e7","e8","t1","t2","t3","t4","t"]
    e = list(energies) + [0.0] * (8 - len(energies))
    tv = list(t_vals) + [0.0] * (4 - len(t_vals))
    row = {
        "SMILES": smiles,
        "e_gap": f"{E_gap:.4f}",
        "HOMO": f"{e[0]:.4f}",
        "LUMO": f"{(e[0] + E_gap):.4f}",
        "e2": f"{e[1]:.4f}",
        "e3": f"{e[2]:.4f}",
        "e4": f"{e[3]:.4f}",
        "e5": f"{e[4]:.4f}",
        "e6": f"{e[5]:.4f}",
        "e7": f"{e[6]:.4f}",
        "e8": f"{e[7]:.4f}",
        "t1": f"{tv[0]:.4f}",
        "t2": f"{tv[1]:.4f}",
        "t3": f"{tv[2]:.4f}",
        "t4": f"{tv[3]:.4f}",
        "t": f"{t_avg:.4f}",
    }
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, type=str)
    parser.add_argument("--p1", required=True, type=int)
    parser.add_argument("--p2", type=int)
    parser.add_argument("--p3", type=int)
    parser.add_argument("--p4", type=int)
    parser.add_argument("--bands", required=True, nargs="+", type=int)
    parser.add_argument("--png", default="E_v_k.png")
    parser.add_argument("--csv", default="through_bond_descriptors.csv")
    args = parser.parse_args()
    smiles = get_smiles_from_dft_sub()

    q, bands = load_bands(args.file)
    E_gap, q_w = find_min_gap(bands)
    band_indices = np.array(args.bands) - 9
    selected = bands[:, band_indices]
    E_all = np.sort(selected[q_w, :])[::-1]

    if args.p4 is not None:
        if args.p2 is None or args.p3 is None:
            print("For 8-band fit, specify --p2, --p3, and --p4.")
            raise SystemExit(2)
        if len(E_all) < 8:
            print("Need at least 8 band energies at q_w for 8-band fit.")
            raise SystemExit(2)
        e1, e2, e3, e4, e5, e6, e7, e8 = E_all[:8]
        for a, b in [(e1, e2), (e1, e3), (e2, e3), (e2, e4), (e3, e4), (e4, e6), (e5, e6), (e6, e8), (e7, e8)]:
            if (a - b) < 0:
                print("Encountered negative argument under square root for 8-band fit")
                raise SystemExit(2)
        t1 = np.sqrt(e1 - e2) * np.sqrt(e1 - e3)
        t2_2 = np.sqrt(e2 - e4) * np.sqrt(e3 - e4)
        t2_3 = np.sqrt(e3 - e4) * np.sqrt(e3 - e5)
        t2 = (t2_2+t2_3)/2
        t3_2 = np.sqrt(e4 - e6) * np.sqrt(e5 - e6)
        t3_4 = np.sqrt(e5 - e6) * np.sqrt(e5 - e7)
        t3 = (t3_2+t3_4)/2
        t4 = np.sqrt(e6 - e8) * np.sqrt(e7 - e8)
        t_avg = (t1 + t2 + t3 + t4) / 4.0
        x1, y1, x2, y_int2 = model_curves(args.p1, args.p2, q_w, e2, e3, t1, t2_2)
        x2, Y_int2, x3, y_int3 = model_curves(args.p2, args.p3, q_w, e4, e5, t2_3, t3_2)
        y2=(y_int2+Y_int2[::-1])/2
        x3, Y_int3, x4, y4 = model_curves(args.p3, args.p4, q_w, e6, e7, t3_4, t4)
        y3=(y_int3+Y_int3[::-1])/2
        #x1, y1, x2, y2 = model_curves(args.p1, args.p2, q_w, e2, e3, t1, t2)
        #x3, y3, x4, y4 = model_curves(args.p3, args.p4, q_w, e6, e7, t3, t4)
        plot_fit(q, bands, x1, y1, x2, y2, e1, e8, E_gap, t_avg, args.png, x3=x3, y3=y3, x4=x4, y4=y4)
        print(f"E_gap (eV): {E_gap:.2f}")
        print(f"epsilonA : {e2:.2f}")
        print(f"epsilonB : {e3:.2f}")
        print(f"epsilonC : {e5:.2f}")
        print(f"epsilonD : {e7:.2f}")
        print(f"t1 : {t1:.2f}")
        print(f"t2 : {t2:.2f}")
        print(f"t3 : {t3:.2f}")
        print(f"t4 : {t4:.2f}")
        print(f"t : {t_avg:.2f}")
        write_csv_all(args.csv, smiles, E_gap, [e1, e2, e3, e4, e5, e6, e7, e8], [t1, t2, t3, t4], t_avg)

    elif args.p3 is not None:
        if args.p2 is None:
            print("For 6-band fit, specify both --p2 and --p3.")
            raise SystemExit(2)
        if len(E_all) < 6:
            print("Need at least 6 band energies at q_w for 6-band fit.")
            raise SystemExit(2)
        e1, e2, e3, e4, e5, e6 = E_all[:6]
        for a, b in [(e1, e2), (e1, e3), (e2, e3), (e2, e4), (e3, e4), (e4, e6), (e5, e6)]:
            if (a - b) < 0:
                print("Encountered negative argument under square root for 6-band fit")
                raise SystemExit(2)
        t1 = np.sqrt(e1 - e2) * np.sqrt(e1 - e3)
        t2_2 = np.sqrt(e2 - e4) * np.sqrt(e3 - e4)
        t2_3 = np.sqrt(e3 - e4) * np.sqrt(e3 - e5)
        t2 = (t2_2+t2_3)/2
        t3 = np.sqrt(e4 - e6) * np.sqrt(e5 - e6)
        t_avg = (t1 + t2 + t3) / 4.0
        x1, y1, x2, y_int2 = model_curves(args.p1, args.p2, q_w, e2, e3, t1, t2_2)
        x2, Y_int2, x3, y3 = model_curves(args.p2, args.p3, q_w, e4, e5, t2_3, t3)
        y2=(y_int2+Y_int2[::-1])/2
        plot_fit(q, bands, x1, y1, x2, y2, e1, e6, E_gap, t_avg, args.png, x3=x3, y3=y3)
        print(f"E_gap (eV): {E_gap:.2f}")
        print(f"epsilonA : {e2:.2f}")
        print(f"epsilonB : {e3:.2f}")
        print(f"epsilonC : {e5:.2f}")
        print(f"t1 : {t1:.2f}")
        print(f"t2 : {t2:.2f}")
        print(f"t3 : {t3:.2f}")
        print(f"t : {t_avg:.2f}")
        write_csv_all(args.csv, smiles, E_gap, [e1, e2, e3, e4, e5, e6], [t1, t2, t3], t_avg)

    elif args.p2 is not None:
        if len(E_all) < 4:
            print("Need at least 4 band energies at q_w for 4-band fit.")
            raise SystemExit(2)
        e1, e2, e3, e4, t1, t2, t = fit_four_band(E_all[:4])
        x1, y1, x2, y2 = model_curves(args.p1, args.p2, q_w, e2, e3, t1, t2)
        plot_fit(q, bands, x1, y1, x2, y2, e1, e4, E_gap, t, args.png)
        print(f"E_gap (eV): {E_gap:.2f}")
        print(f"epsilonA : {e2:.2f}")
        print(f"epsilonB : {e3:.2f}")
        print(f"epsilon : {(e2 + e3) / 2:.2f}")
        print(f"t : {t:.2f}")
        write_csv_all(args.csv, smiles, E_gap, [e1, e2, e3, e4], [t1, t2], t)

    elif args.p1 is not None:
        if len(E_all) < 2:
            print("Need at least 2 band energies at q_w for 2-band fit. (Include HOMO)")
            raise SystemExit(2)
        band_indices = np.array([0,-1]+args.bands) - 9
        selected = bands[:, band_indices]
        E_all = np.sort(selected[q_w, :])[::-1]
        e1, e2, e3, e4, t1, t2, t = fit_four_band(E_all[:4])
        # assuming interaction with LUMO
        t = t2/4
        x1, y1, x2, y2 = model_curves(args.p1, args.p1, q_w, e2, e3, t1, t2)
        plot_fit(q, bands, x2, y2, x2, y2, e1, e4, E_gap, t, args.png)
        print(f"E_gap (eV): {E_gap:.2f}")
        print(f"epsilonA : {e3:.2f}")
        print(f"epsilonB : {e4:.2f}")
        print(f"epsilon : {(e2 + e3) / 2:.2f}")
        print(f"t : {t:.2f}")
        write_csv_all(args.csv, smiles, E_gap, [e3, e4], [t1, t2], t)

    else:
        print("Please specify --p2 for 4-band, --p2 and --p3 for 6-band, or --p2 --p3 --p4 for 8-band fits.")
        raise SystemExit(2)

if __name__ == "__main__":
    main()
