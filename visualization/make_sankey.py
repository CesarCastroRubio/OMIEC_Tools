import os
import sys
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
from collections import defaultdict

# Ovito default colors
ATOM_COLORS = {
    "C": "#909090",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "S": "#B3B300",
    "F": "#80B3FF",
}

def darken(hex_color, factor=0.8):
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    r = int(r * factor)
    g = int(g * factor)
    b = int(b * factor)
    return f"rgb({r},{g},{b})"

def closest_row(df, target_v):
    vcol = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    idx = (vcol - target_v).abs().idxmin()
    return df.iloc[idx]

def read_capacitance_file(path, v_measured, with_err=False):
    if not os.path.exists(path):
        return (0.0, 0.0) if with_err else 0.0
    df = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
    # Invert V for lookup
    target_v = -float(v_measured)
    row = closest_row(df, target_v)
    if with_err:
        return float(row[1]), 5*float(row[2])
    else:
        return float(row[1])

def make_sankey_plot(indir, label, contribs, total_c, total_cerr):
    atom_nodes = sorted({a for a, _, _ in contribs if a not in ("Spilling", "Electron Spilling")})
    orbs = ["s", "p"]

    existing = {(a, o) for a, o, _ in contribs if a not in ("Spilling", "Electron Spilling")}
    for atom in atom_nodes:
        for orb in orbs:
            if (atom, orb) not in existing:
                contribs.append((atom, orb, 0.0))

    atom_totals = {a: sum(c for x, o, c in contribs if x == a) for a in atom_nodes}
    orbital_totals = {(a, o): c for a, o, c in contribs if a not in ("Spilling", "Electron Spilling")}

    contrib_sum = sum(c for a, _, c in contribs if a not in ("Spilling", "Electron Spilling"))
    spilling = total_c - contrib_sum

    # Nodes
    nodes = ["Total"] + atom_nodes + [f"{a}-{o}" for a, o, _ in contribs if a not in ("Spilling", "Electron Spilling")]
    if abs(spilling) > 1e-6:
        nodes.extend(["SpillingDummy", "Spilling"])
    nodes.append("FinalDummy")

    # Labels
    node_labels = []
    for n in nodes:
        if n == "Total":
            node_labels.append(f"Sim. C*: {total_c:.0f} +/- {total_cerr:.0f} F/cm³")
        elif n == "Spilling":
            node_labels.append(f"Spilling: {spilling:.1f} F/cm³")
        elif n in ("SpillingDummy", "FinalDummy"):
            node_labels.append("")
        elif "-" in n:
            atom, orb = n.split("-")
            val = orbital_totals.get((atom, orb), 0.0)
            node_labels.append(f"{orb}: {val:.1f} F/cm³")
        else:
            val = atom_totals.get(n, 0.0)
            node_labels.append(f"{n}: {val:.1f} F/cm³")

    # Colors
    colors = []
    for n in nodes:
        if n == "Total":
            colors.append("rgb(0,0,0)")
        elif n in ("Spilling","SpillingDummy"):
            colors.append("rgb(92,179,130)")
        elif n == "FinalDummy":
            colors.append("white")
        elif n in ATOM_COLORS:
            colors.append(darken(ATOM_COLORS[n]))
        else:
            atom = n.split("-")[0]
            colors.append(darken(ATOM_COLORS.get(atom, "#CCCCCC")))

    node_index = {n: i for i, n in enumerate(nodes)}

    # Links
    links_src, links_tgt, links_val, links_col = [], [], [], []
    alpha=0.8

    # Total → Atoms
    for atom, c_val in atom_totals.items():
        if abs(c_val) > 0:
            links_src.append(node_index["Total"])
            links_tgt.append(node_index[atom])
            links_val.append(c_val)
            rgb = darken(ATOM_COLORS.get(atom, "#CCCCCC"))
            rgba = rgb.replace("rgb", "rgba").replace(")", f",{alpha})")
            links_col.append(rgba)

    # Total → SpillingDummy → Spilling → FinalDummy
    if abs(spilling) > 1e-6:
        links_src.append(node_index["Total"])
        links_tgt.append(node_index["SpillingDummy"])
        links_val.append(spilling)
        links_col.append("rgba(92,179,130,0.8)")

        links_src.append(node_index["SpillingDummy"])
        links_tgt.append(node_index["Spilling"])
        links_val.append(spilling)
        links_col.append("rgba(92,179,130,0.8)")

        links_src.append(node_index["Spilling"])
        links_tgt.append(node_index["FinalDummy"])
        links_val.append(1e-10)
        links_col.append("rgba(0,0,0,0)")

    # Atom → Orbital → FinalDummy
    for (atom, orbital), c_val in orbital_totals.items():
        links_src.append(node_index[atom])
        links_tgt.append(node_index[f"{atom}-{orbital}"])
        links_val.append(max(c_val, 1e-10))
        rgb = darken(ATOM_COLORS.get(atom, "#CCCCCC"))
        rgba = rgb.replace("rgb", "rgba").replace(")", f",{alpha})")
        links_col.append(rgba)
    
        links_src.append(node_index[f"{atom}-{orbital}"])
        links_tgt.append(node_index["FinalDummy"])
        links_val.append(1e-10)
        links_col.append("rgba(0,0,0,0.0)")


    # Build fig
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=25,
            thickness=5,
            line=dict(color="black", width=2),
            label=node_labels,
            color=colors,
        ),
        link=dict(
            source=links_src,
            target=links_tgt,
            value=links_val,
            color=links_col,
        )
    )])

    fig.update_layout(
        font=dict(size=15, color="black", family="Arial Black", shadow="1px 1px 0px white"),
        margin=dict(l=0, r=0, t=20, b=20),
    )

    outpath = os.path.join(indir, "sankey.pdf")
    fig.write_image(outpath, format="pdf")

def main():
    indir = sys.argv[1]
    sim_file = sys.argv[2]

    label = "_".join(os.path.basename(indir).split("_")[:2])

    sim_df = pd.read_csv(sim_file)
    sim_row = sim_df.loc[sim_df['label'] == label]
    if sim_row.empty:
        raise ValueError(f"{label} not found in {sim_file}")
    v_measured = float(sim_row.iloc[0, -1])

    total_path = os.path.join(indir, "capacitance.dat")
    total_c, total_cerr = read_capacitance_file(total_path, v_measured, with_err=True)

    contribs = []
    for f in os.listdir(indir):
        if f.startswith("capacitance_") and f.endswith(".dat") and f != "capacitance.dat":
            base = f.replace("capacitance_", "").replace(".dat", "")
            parts = base.split("_")
            if len(parts) == 2:
                atom, orbital = parts
            elif len(parts) == 3 and parts[0] == "dos":
                atom, orbital = parts[1], parts[2]
            else:
                raise ValueError(f"Unexpected file naming: {f}")
            path = os.path.join(indir, f)
            c_val = read_capacitance_file(path, v_measured, with_err=False)
            contribs.append({"atom": atom, "orbital": orbital, "contribution": c_val})

    present_atoms = sorted({c["atom"] for c in contribs})
    orbs = ["s", "p"]
    for atom in present_atoms:
        for orb in orbs:
            if not any((c["atom"] == atom and c["orbital"] == orb) for c in contribs):
                contribs.append({"atom": atom, "orbital": orb, "contribution": 0.0})

    contribs = [c for c in contribs if c.get("atom") not in ("Spilling", "Spilling")]

    result = {
        "label": label,
        "V_measured": v_measured,
        "total_C": total_c,
        "total_C_err": total_cerr,
        "contributions": contribs
    }

    sum_contribs = sum(c["contribution"] for c in contribs)
    spill = total_c - sum_contribs
    if abs(spill) > 1e-6:
        result["contributions"].append({
            "type": "Spilling",
            "contribution": spill
        })

    plot_contribs = [(c["atom"], c["orbital"], c["contribution"]) for c in contribs if "atom" in c and "orbital" in c]

    make_sankey_plot(indir, label, plot_contribs, total_c, total_cerr)

    out_path = os.path.join(indir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()
