import sys
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

def load_data(filename, lower_cutoff, upper_cutoff):
	q, intensity = np.loadtxt(filename, comments='#', unpack=True)

	# get rid of second intensity
	intensity = np.delete(intensity, [1])
	q = np.delete(q, [1])
	q0 = intensity[0]

	# filter zero intensities
	mask = intensity > 0
	q = q[mask]
	intensity = intensity[mask]

	# filter q < upper_cutoff and preprocess intensity
	mask = q < upper_cutoff
	q = q[mask]
	intensity = intensity[mask]

	# filter q > lower_cutoff
	mask = q >= lower_cutoff
	q = q[mask]
	intensity = intensity[mask]

	return q, q0, q**2 * intensity* 100/q0

def multigaussian(x, *params):
	offset = params[0]
	y = np.ones_like(x) * offset
	n = (len(params) - 1) // 3
	for i in range(n):
		A = params[1 + 3*i]
		mu = params[1 + 3*i + 1]
		sigma = params[1 + 3*i + 2]
		y += A * np.exp(-(x - mu)**2 / (2 * sigma**2))
	return y


def fit_multigaussian(q, intensity, n_gaussians, lower_cutoff, upper_cutoff):
	peaks, properties = find_peaks(intensity, height=np.mean(intensity))
	peak_heights = properties['peak_heights']
	sorted_idx = np.argsort(peak_heights)[::-1]
	mu_guesses, A_guesses = [], []
	for idx in sorted_idx[:n_gaussians]:
		mu_guesses.append(q[peaks[idx]])
		A_guesses.append(peak_heights[idx])
	if len(mu_guesses) < n_gaussians:
		extra = n_gaussians - len(mu_guesses)
		extra_mus = np.linspace(lower_cutoff, upper_cutoff, extra+2)[1:-1]
		mu_guesses += list(extra_mus)
		A_guesses += [np.mean(intensity)] * extra

	sigma_guess = (np.max(q) - np.min(q)) / (2 * n_gaussians)

	# offset
	initial = [np.min(intensity)]
	lower = [0]
	upper = [np.inf]

	# gaussians
	for A, mu in zip(A_guesses, mu_guesses):
		initial += [A, mu, sigma_guess]
		lower += [0, 0, 0.01]
		upper += [np.inf, upper_cutoff, 100]

	popt, pcov = curve_fit(
		multigaussian, q, intensity,
		p0=initial,
		bounds=(lower, upper)
	)
	return popt, pcov

if __name__ == "__main__":
	if len(sys.argv) < 5:
		print("Usage: python xray_features.py <datafile> <n_gaussians> <lower_cutoff> <upper_cutoff>")
		sys.exit(1)

	filename = sys.argv[1]
	n_gaussians = int(sys.argv[2])
	lower_cutoff = float(sys.argv[3])
	upper_cutoff = float(sys.argv[4])

	q, q0, intensity = load_data(filename, lower_cutoff, upper_cutoff)
	popt, pcov = fit_multigaussian(q, intensity, n_gaussians, lower_cutoff, upper_cutoff)

	# Sort fitted parameters by decreasing mu
	params = [(popt[3*i], popt[3*i+1], popt[3*i+2]) for i in range(n_gaussians)]
	sorted_params = sorted(params, key=lambda x: x[1], reverse=True)

	# Print
	offset = popt[0]
	print(f"offset = {offset:.6g}")

	gaussians = []
	for i in range(n_gaussians):
		A = popt[1 + 3*i]
		mu = popt[1 + 3*i + 1]
		sigma = popt[1 + 3*i + 2]
		gaussians.append((A, mu, sigma))
	
	# Sort by mu descending if you want
	sorted_gaussians = sorted(gaussians, key=lambda g: g[1], reverse=True)
	s2fwhm=2*np.sqrt(2*np.log(2))
	
	print(f"q(Å-1) FWHM Amplitude")
	for i, (A, mu, sigma) in enumerate(sorted_gaussians, 1):
		print(f"{mu:.4f} {s2fwhm*sigma:.4f} {A:.4f}")

	# Plot data and overall fit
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
	
	x_fit = np.linspace(np.min(q), np.max(q), 800)
	y_fit = multigaussian(x_fit, *popt)
	y_model_at_data = multigaussian(q, *popt)
	residuals = intensity - y_model_at_data
	
	fig, ax = plt.subplots()
	ax.scatter(q, intensity, s=8, facecolors='none', edgecolors='black', linewidths=0.8, label='Simulated Data')
	ax.plot(x_fit, y_fit, color='crimson', linewidth=1.2, label='Fit')
	ax.set_xlabel(r"$q$ (Å$^{-1}$)")
	ax.set_ylabel(r"Simulated $q^2~I(q)$ (a.u.)")
	ax.minorticks_on()
	ax.tick_params(which='both', top=True, right=True)
	for spine in ['top', 'right']:
		ax.spines[spine].set_visible(True)
	leg = ax.legend(frameon=False, handlelength=1.6)
	
	fig.tight_layout()
	#plt.show()
	plt.savefig("xray.pdf")
