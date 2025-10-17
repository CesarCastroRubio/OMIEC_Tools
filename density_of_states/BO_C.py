import os
import sys
import argparse
import numpy as np
import pandas as pd
import warnings
from scipy.stats import pearsonr
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error, mean_squared_error
from ax.service.managed_loop import optimize
from get_C_at_V import CapacitanceAnalyzer

# Suppress GPyTorch numerical warnings
warnings.filterwarnings("ignore", category=UserWarning)

def ccc(y_true, y_pred):
	mean_true = np.mean(y_true)
	mean_pred = np.mean(y_pred)
	var_true = np.var(y_true)
	var_pred = np.var(y_pred)
	cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
	return (2 * cov) / (var_true + var_pred + (mean_true - mean_pred) ** 2)

def mape(y_true, y_pred):
	return np.mean(np.abs((y_true - y_pred) / y_true))

def load_experiment_and_simulated(functional):
	exp_file = os.path.join("..", "experimental_data", "experimental_data_cleaned.csv")
	sim_file = f"simulated_capacitance_{functional}.csv"
	exp_df = pd.read_csv(exp_file)
	sim_df = pd.read_csv(sim_file)
	return exp_df, sim_df

def metric(functional, v_ref, v_ref_lit, epsilon):
	exp_df, sim_df = load_experiment_and_simulated(functional)
	c_exp_list, c_sim_list = [], []

	for _, row in exp_df.iterrows():
		label = row["label"]
		source = row["Source"]
		dirname = f"{label}_{functional}"
		if not os.path.isdir(dirname):
			continue

		sim_row = sim_df.loc[sim_df["label"] == label]
		if sim_row.empty:
			continue

		v_th = float(sim_row["V_th"].values[0])
		v_off = float(sim_row["V_off"].values[0])
		v_fermi = float(sim_row["V_fermi"].values[0])

		if source == 1:
			analyzer = CapacitanceAnalyzer(dirname, v_th, v_off, v_fermi, v_ref=v_ref, epsilon=epsilon)
		else:
			analyzer = CapacitanceAnalyzer(dirname, v_th, v_off, v_fermi, v_ref=v_ref_lit, epsilon=epsilon)
		c_sim, _ = analyzer.analyze()

		c_exp = float(row["C"])
		c_exp_err = float(row["C_err"])

		if c_exp_err == 0 and row["Mobility_err"] != 0 and row["MuC_err"] != 0 and int(row["Source"]) != 1:
			c_exp = row["MuC"] / row["Mobility"]
			c_exp_err = c_exp * np.sqrt(
				(row["MuC_err"] / row["MuC"])**2 + (row["Mobility_err"] / row["Mobility"])**2
			)

		c_exp_list.append(c_exp)
		c_sim_list.append(c_sim)

	if len(c_exp_list) < 2:
		return 0.0

	c_exp_arr = np.array(c_exp_list)
	c_sim_arr = np.array(c_sim_list)
	c_exp_arr_log = np.log(np.array(c_exp_list))
	c_sim_arr_log = np.log(np.array(c_sim_list))
	CCC_log = ccc(c_exp_arr_log, c_sim_arr_log)
	CCC = ccc(c_exp_arr, c_sim_arr)
	r_val, _ = pearsonr(c_exp_arr, c_sim_arr)
	r2_val = r_val**2
	r_val_log, _ = pearsonr(c_exp_arr_log, c_sim_arr_log)
	r2_val_log = r_val_log**2
	return (CCC_log*r2_val_log)

def optimize_with_ax(functional, total_trials=10):
	def evaluation_fn(params):
		v_ref = params.get("v_ref")
		v_ref_lit = params.get("v_ref_lit")
		epsilon = params.get("epsilon")
		score = metric(functional, v_ref, v_ref_lit, epsilon)
		print(score)
		return {"score": (score, 0.01)}

	parameters = [
		{"name": "v_ref", "type": "range", "bounds": [-5.5, -5.0], "value_type": "float"},
		{"name": "v_ref_lit", "type": "range", "bounds": [-4.75, -4.0], "value_type": "float"},
		{"name": "epsilon", "type": "range", "bounds": [-1, 1], "value_type": "float"},
	]

	best_params, best_values, experiment, model = optimize(
		parameters=parameters,
		evaluation_function=evaluation_fn,
		objective_name="score",
		minimize=False,
		total_trials=total_trials,
	)

	return best_params, best_values, experiment, model

def refine_with_local_search(functional, bo_best):
	print("Starting local refinement around BO best...")

	def obj(x):
		return -metric(functional, x[0], x[1], x[2])

	res = minimize(
		obj,
		[bo_best["v_ref"], bo_best["v_ref_lit"], bo_best["epsilon"]],
		method="Nelder-Mead",
		options={"maxiter": 1000, "xatol": 1e-12, "fatol": 1e-12, "disp": True},
	)

	refined_params = {"v_ref": res.x[0], "v_ref_lit": res.x[1], "epsilon": res.x[2]}
	refined_score = -res.fun
	return refined_params, refined_score

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--functional", help="functional name, e.g. b3lyp")
	parser.add_argument("--optimize", action="store_true", help="run Bayesian optimization over v_ref, epsilon")
	parser.add_argument("--trials", type=int, default=50, help="number of BO trials")
	args = parser.parse_args()

	if args.optimize:
		# Bayesian Optimization
		best_params, best_vals, _, _ = optimize_with_ax(args.functional, total_trials=args.trials)
		means, cov = best_vals
		score_best = means["score"] if isinstance(means, dict) else means
		print(f"AX best params: {best_params}, score={score_best:.5f}")

		# Refinement
		refined_params, refined_score = refine_with_local_search(args.functional, best_params)
		print(f"{refined_params['v_ref']} {refined_params['v_ref_lit']} {refined_params['epsilon']} \n refined_score={refined_score:.5f}")

	else:
		exp_df, sim_df = load_experiment_and_simulated(args.functional)
		for _, row in exp_df.iterrows():
			label = row["label"]
			dirname = f"{label}_{args.functional}"
			if not os.path.isdir(dirname):
				continue
			sim_row = sim_df.loc[sim_df["label"] == label]
			if sim_row.empty:
				continue
			v_th = float(sim_row["V_th"].values[0])
			v_off = float(sim_row["V_off"].values[0])
			v_fermi = float(sim_row["V_fermi"].values[0])
			analyzer = CapacitanceAnalyzer(dirname, v_th, v_off, v_fermi)
			c_sim, c_sim_err = analyzer.analyze()
			c_exp = float(row["C"])
			c_exp_err = float(row["C_err"])
			if c_exp_err == 0 and row["Mobility_err"] != 0 and row["MuC_err"] != 0 and int(row["Source"]) != 1:
				c_exp = row["MuC"] / row["Mobility"]
				c_exp_err = c_exp * np.sqrt(
					(row["MuC_err"] / row["MuC"])**2 + (row["Mobility_err"] / row["Mobility"])**2
				)
			sys.stdout.write(f"{label},{c_sim:.6e},{c_sim_err:.6e},{c_exp:.6e},{c_exp_err:.6e}\n")

if __name__ == "__main__":
	main()
