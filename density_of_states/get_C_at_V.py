import os
import sys
import pandas as pd
import numpy as np

class CapacitanceAnalyzer:
	def __init__(self, indir, v_th, v_off, v_fermi, v_ref=-4.56751, epsilon=0.2338):
		self.indir = indir
		self.v_th = v_th
		self.v_off = v_off
		self.v_fermi = v_fermi
		self.v_ref = v_ref
		self.epsilon = epsilon
		self.v_measured = None

	def _closest_row(self, df, target_v):
		vcol = pd.to_numeric(df.iloc[:, 0], errors="coerce")
		idx = (vcol - target_v).abs().idxmin()
		return df.iloc[idx]

	def _read_capacitance_file(self, path, v_measured, with_err=False):
		if not os.path.exists(path):
			return (0.0, 0.0) if with_err else 0.0
		df = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
		target_v = -float(v_measured)
		row = self._closest_row(df, target_v)
		if with_err:
			return float(row[1]), float(row[2])
		else:
			return float(row[1])

	def get_measured_voltage(self):
		self.v_measured = (self.v_ref - self.v_fermi) + self.v_off + self.epsilon * self.v_th
		return self.v_measured


	def analyze(self):
		if self.v_measured is None:
			self.get_measured_voltage()
		total_path = os.path.join(self.indir, "capacitance.dat")
		return self._read_capacitance_file(total_path, self.v_measured, with_err=True)


def concordance_cc(y_true, y_pred):
	mean_true = np.mean(y_true)
	mean_pred = np.mean(y_pred)
	var_true = np.var(y_true)
	var_pred = np.var(y_pred)
	cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
	return (2 * cov) / (var_true + var_pred + (mean_true - mean_pred) ** 2)


def main():
	functional = sys.argv[1]
	exp_file = os.path.join("..", "experimental_data", "experimental_data_cleaned.csv")
	#exp_file = os.path.join("..", "experimental_data", "experimental_data_cleaned_lit.csv")
	sim_file = f"simulated_capacitance_{functional}.csv"

	exp_df = pd.read_csv(exp_file)
	sim_df = pd.read_csv(sim_file)

	c_exp_all, c_exp_err_all, c_sim_all, c_sim_err_all, source_all = [], [], [], [], []

	for _, row in exp_df.iterrows():
		label = row["label"]
		dirname = f"{label}_{functional}"
		if not os.path.isdir(dirname):
			print(f"Warning: Directory {dirname} not found, skipping.")
			continue

		sim_row = sim_df.loc[sim_df['label'] == label]
		if sim_row.empty:
			print(f"Warning: {label} not found in {sim_file}, skipping.")
			continue

		v_th = float(sim_row["V_th"].values[0])
		v_off = float(sim_row["V_off"].values[0])
		v_fermi = float(sim_row["V_fermi"].values[0])

		analyzer = CapacitanceAnalyzer(dirname, v_th, v_off, v_fermi)
		c_sim, c_sim_err = analyzer.analyze()

		c_exp = float(row["C"])
		c_exp_err = float(row["C_err"])
		source = int(row["Source"])

		if c_exp_err == 0 and row["Mobility_err"] != 0 and row["MuC_err"] != 0 and source != 1:
			c_exp = row["MuC"] / row["Mobility"]
			c_exp_err = c_exp * np.sqrt(
				(row["MuC_err"] / row["MuC"])**2 + (row["Mobility_err"] / row["Mobility"])**2
			)

		print(f"{label}: Simulated C = {c_sim}, C_err = {c_sim_err}; Experimental C = {c_exp}, C_err = {c_exp_err}")

		c_exp_all.append(c_exp)
		c_exp_err_all.append(c_exp_err)
		c_sim_all.append(c_sim)
		c_sim_err_all.append(c_sim_err)
		source_all.append(source)

	c_exp_all = np.array(c_exp_all)
	c_exp_err_all = np.array(c_exp_err_all)
	c_sim_all = np.array(c_sim_all)
	c_sim_err_all = np.array(c_sim_err_all)
	source_all = np.array(source_all)

if __name__ == "__main__":
	main()

