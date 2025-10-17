import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
import sys
import os

def load_sq_data(filename):
	with open(filename, 'r') as f:
		lines = f.readlines()
	data_start_idx = 2  # Skip header and column labels
	data = np.genfromtxt(lines[data_start_idx:], dtype=float)

	qr = data[:, 0]
	qz = data[:, 1]
	sq = data[:, 2]

	q_vectors = np.stack([qr, qz], axis=1)
	return q_vectors, sq

def plot_sq_slice(q_vectors, sq, mode=1):
    mode_map = {
        1: (0, 1, r"$q_r~(\AA^{-1})$", r"$q_z~(\AA^{-1})$"),
    }
    i, j, xlabel, ylabel = mode_map[mode]

    x = q_vectors[:, i]-((np.max(q_vectors[:, i])-np.min(q_vectors[:, i])))/2
    y = q_vectors[:, j]
    sq = np.sqrt(sq)
    vmax = np.percentile(sq, 98.6)

    interpolate=True
    #interpolate=False
    if interpolate:
        xi = np.linspace(np.min(x), np.max(x), 601)
        yi = np.linspace(np.min(y), np.max(y), 600)
        Xi, Yi = np.meshgrid(xi, yi)
        Zi = griddata((x, y), sq, (Xi, Yi), method='linear')
        Zi = gaussian_filter(Zi, sigma=2)

        plt.figure(figsize=(10, 5))
        im = plt.pcolormesh(Xi, Yi, Zi, shading='auto', cmap='jet', vmax=vmax)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.xlim((-2.5,2.5))
        plt.ylim((0,2.5))
        plt.colorbar(im, label=r"$S(\mathbf{Q})$")
        plt.tight_layout()
        plt.show()
    else:
        plt.figure(figsize=(10, 5))
        sc = plt.scatter(x, y, c=sq, s=1, marker=",", cmap='jet', vmax=vmax)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.colorbar(sc, label=r"$S(\mathbf{Q})$")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
	mode = 1
	filename = sys.argv[1]
	q_vectors, sq = load_sq_data(filename)
	plot_sq_slice(q_vectors, sq, mode=mode)
