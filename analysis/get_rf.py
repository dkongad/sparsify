import numpy as np
import matplotlib 
import matplotlib.pyplot as plt
import os, sys
import re
import scipy
from tqdm import tqdm
import argparse

import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.utils import save_image

sys.path.append(os.path.expanduser('~') + '/Activation-Maximization')
import act_max_util as amu


# import the autoencoder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.autoencoder import Autoencoder
from src.solver import *

def z_score(image):
	"""
	Perform Z-score normalization (mean = 0, standard deviation = 1).

	Args:
		image (2D numpy array): Grayscale image.

	Returns:
		2D numpy array: Z-score normalized image.
	"""
	img_mean = np.mean(image)
	img_std = np.std(image)

	# Avoid division by zero if all pixel values are the same
	if img_std == 0:
		return np.zeros_like(image)

	normalized_image = (image - img_mean) / img_std

	return normalized_image

def compute_spatial_frequencies(image):
	"""
	Compute the spatial frequency using the Fourier Transform for a single image.

	Args:
		image (2D numpy array): Grayscale image as a 2D numpy array.

	Returns:
		2D numpy array: The spatial frequency spectrum of the image.
	"""
	# Perform 2D Fourier Transform on the image
	f_transform = np.fft.fft2(z_score(image))
	# Shift the zero frequency component to the center
	f_shifted = np.fft.fftshift(f_transform)
	# Compute the magnitude spectrum (power at each frequency)
	magnitude_spectrum = np.abs(f_shifted) ** 2

	return magnitude_spectrum

def radial_average(image, center=None):
	"""
	Compute the radially averaged power spectral density (PSD).

	Args:
		image (2D numpy array): 2D power spectrum.
		center (tuple): Center point to calculate radial distances from. If None, use image center.

	Returns:
		1D numpy array: Radially averaged PSD.
	"""
	# Get image size
	y, x = np.indices(image.shape)

	if center is None:
		center = (image.shape[0] // 2, image.shape[1] // 2)

	# Compute the radial distance of each point from the center
	r = np.sqrt((x - center[1])**2 + (y - center[0])**2)
	r = r.astype(np.int)

	# Compute the radial average by binning pixels with the same radius
	radial_mean = np.bincount(r.ravel(), image.ravel()) / np.bincount(r.ravel())

	return radial_mean

def compute_radial_psds(images):
	"""
	Computes the radially averaged PSD for a list of images.

	Args:
		images (list of 2D numpy arrays): List of grayscale images as 2D numpy arrays.

	Returns:
		list of 1D numpy arrays: Radially averaged PSDs for all images.
	"""
	radial_psds = []

	for image in images:
		magnitude_spectrum = compute_spatial_frequencies(image)
		radial_psd = radial_average(magnitude_spectrum)
		radial_psds.append(radial_psd)

	return radial_psds

def compute_average_radial_psd(images):
	"""
	Computes the average radially averaged PSD for a list of images.

	Args:
		images (list of 2D numpy arrays): List of grayscale images as 2D numpy arrays.

	Returns:
		1D numpy array: Average radially averaged PSD across all images.
	"""
	total_radial_psd = None

	for image in images:
		# Compute the spatial frequency spectrum for the image
		magnitude_spectrum = compute_spatial_frequencies(image)
		
		# Compute the radially averaged PSD for the image
		radial_psd = radial_average(magnitude_spectrum)
		
		if total_radial_psd is None:
			total_radial_psd = radial_psd
		else:
			# Add the current image's radial PSD to the total
			total_radial_psd += radial_psd

	# Compute the average radial PSD across all images
	avg_radial_psd = total_radial_psd / len(images)

	return avg_radial_psd

def plot_comparison_radial_psd(images1, images2, label1='Set 1', label2='Set 2'):
	"""
	Plots and compares the radially averaged PSD for two lists of images.

	Args:
		images1 (list of 2D numpy arrays): First list of grayscale images as 2D numpy arrays.
		images2 (list of 2D numpy arrays): Second list of grayscale images as 2D numpy arrays.
		label1 (str): Label for the first list of images.
		label2 (str): Label for the second list of images.
	"""
	# Compute average radially averaged PSD for each set of images
	avg_radial_psd1 = compute_average_radial_psd(images1)
	avg_radial_psd2 = compute_average_radial_psd(images2)

	# Ensure both PSDs have the same length by padding the shorter one
	min_length = min(len(avg_radial_psd1), len(avg_radial_psd2))
	avg_radial_psd1 = avg_radial_psd1[:min_length]
	avg_radial_psd2 = avg_radial_psd2[:min_length]

	# Plot the radially averaged PSDs
	plt.figure(figsize=(5, 5))
	plt.plot(avg_radial_psd1, label=label1)
	plt.plot(avg_radial_psd2, label=label2)
	plt.title('Comparison of Radially Averaged Power Spectra')
	plt.xlabel('Spatial Frequency')
	plt.ylabel('Power (log scale)')
	plt.yscale('log')
	plt.legend()
	plt.grid(True)
	plt.ylim(100,10000)
	return plt.gcf()

def bin_psds(radial_psds, bin_edges):
	"""
	Bin the PSDs into frequency ranges defined by bin_edges.

	Args:
		radial_psds (list of 1D numpy arrays): List of radially averaged PSDs.
		bin_edges (list or array): Edges of the frequency bins.

	Returns:
		2D numpy array: Binned PSD values for all images.
	"""
	binned_psds = []

	for radial_psd in radial_psds:
		# Compute the sum of PSD values within each bin
		binned_psd, _ = np.histogram(np.arange(len(radial_psd)), bins=bin_edges, weights=radial_psd)
		binned_psds.append(binned_psd)

	return np.array(binned_psds)

def plot_binned_psd_comparison(images1, images2, bin_edges, label1='Set 1', label2='Set 2',jitter=0.05):
	"""
	Plot histogram comparisons of binned radially averaged PSDs for two image sets.

	Args:
		images1 (list of 2D numpy arrays): First list of grayscale images as 2D numpy arrays.
		images2 (list of 2D numpy arrays): Second list of grayscale images as 2D numpy arrays.
		bin_edges (list or array): Frequency bin edges.
		label1 (str): Label for the first list of images.
		label2 (str): Label for the second list of images.
	"""
	# Compute radial PSDs for both sets of images
	radial_psds1 = compute_radial_psds(images1)
	radial_psds2 = compute_radial_psds(images2)

	# Bin the PSDs
	binned_psds1 = bin_psds(radial_psds1, bin_edges)
	binned_psds2 = bin_psds(radial_psds2, bin_edges)

	# Compute the average binned PSD for each set
	avg_binned_psd1 = np.mean(binned_psds1, axis=0)
	avg_binned_psd2 = np.mean(binned_psds2, axis=0)

	# Compute standard deviations for shading (optional)
	std_binned_psd1 = np.std(binned_psds1, axis=0)
	std_binned_psd2 = np.std(binned_psds2, axis=0)

	# Plot the binned PSD as histograms
	bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

	plt.figure(figsize=(5, 5))

	# Plot for Set 1
	plt.bar(bin_centers - 0.2, avg_binned_psd1, width=0.5, label=label1, alpha=0.6, align='center')

	# Plot for Set 2
	plt.bar(bin_centers + 0.2, avg_binned_psd2, width=0.5, label=label2, alpha=0.6, align='center')

	for i in range(binned_psds1.shape[0]):
		jitter_x1 = bin_centers - 0.1 + np.random.uniform(-jitter, jitter, size=len(bin_centers))
		plt.scatter(jitter_x1, binned_psds1[i], color='blue', alpha=0.4, s=10)

	# Scatter plot for individual points in Set 2
	for i in range(binned_psds2.shape[0]):
		jitter_x2 = bin_centers + 0.1 + np.random.uniform(-jitter, jitter, size=len(bin_centers))
		plt.scatter(jitter_x2, binned_psds2[i], color='brown', alpha=0.4, s=10)

	plt.xlabel('Spatial Frequency (Binned)')
	plt.ylabel('Average Power')
	plt.yscale('log')
	plt.title('Comparison of Binned Radially Averaged Power Spectra')
	plt.legend()
	plt.grid(True)

	return plt.gcf()
	
def find_last_epoch(directory):
	latest_epoch = -1
	# List all files in the specified directory
	files = os.listdir(directory)
	for file in files:
		# Check if the file is a .pth file
		if file.endswith('.pth'):
			# Use regex to extract the epoch number
			match = re.search(r'epoch(\d+)', file)
			if match:
				epoch = int(match.group(1))
				# Update if this epoch is the latest
				if epoch > latest_epoch:
					latest_epoch = epoch
						
	return latest_epoch

if __name__ == "__main__":
	## Set font size
	matplotlib.rcParams.update({'font.size': 16})

	run_id = '2024-09-24_105997'
	modelpath = os.path.expanduser('~') + '/sparsify_models/AE/MNIST/{}/'.format(run_id)
	plotpath = os.path.expanduser('~') + '/sparsify_plots/RF/{}/'.format(run_id)
	if not os.path.exists(plotpath):
		os.makedirs(plotpath)

	# Load model
	## define the model
	n_input = 28*28#32*32*3
	n_layers = 3
	n_hidden_ls = [512,256,32]

	sae = Autoencoder(n_input,n_hidden_ls,n_layers)
	dae = Autoencoder(n_input,n_hidden_ls,n_layers)

	epoch = find_last_epoch(modelpath + 'Static/')
	print('Loading model weights from epoch', epoch)

	sae_weights = torch.load(modelpath + 'Static/model_weights_epoch{}.pth'.format(epoch))
	sae.load_state_dict(sae_weights)

	
	dae_weights = torch.load(modelpath + 'Dev/cell_division/model_weights_epoch{}.pth'.format(epoch))
	dae.load_state_dict(dae_weights)

	## Activation maximization
	data = torch.randn(28, 28)
	data = data.unsqueeze(0)
	input = data.view(data.size(0), -1)
	input.requires_grad_(True)
	print(input.shape)
	
	
	steps = 100                 # perform 100 iterations
	unit = 0                 # flamingo class of Imagenet
	alpha = torch.tensor(100)   # learning rate (step size) 
	verbose = False              # print activation every step
	L2_Decay = True             # enable L2 decay regularizer
	Gaussian_Blur = False        # enable Gaussian regularizer
	Norm_Crop = False            # enable norm regularizer
	Contrib_Crop = False         # enable contribution regularizer

	

	


	print('------------SAE------------')
	activation_dictionary = {}
	layer_name = 'bottle_neck'
	sae.encoder.encoder_3.register_forward_hook(amu.layer_hook(activation_dictionary, layer_name))
	sae_rf_ls = []
	for i in range(32):
		output = amu.act_max(network=sae,
						input=input,
						layer_activation=activation_dictionary,
						layer_name=layer_name,
						unit=i,
						steps=steps,
						alpha=alpha,
						verbose=verbose,
						L2_Decay=L2_Decay,
						Gaussian_Blur=Gaussian_Blur,
						Norm_Crop=Norm_Crop,
						Contrib_Crop=Contrib_Crop,
						)
		sae_rf_ls.append(output.detach().numpy().reshape(28,28))

	print('------------DAE------------')
	activation_dictionary = {}
	layer_name = 'bottle_neck'
	dae.encoder.encoder_3.register_forward_hook(amu.layer_hook(activation_dictionary, layer_name))

	dae_rf_ls = []
	for i in range(32):
		output = amu.act_max(network=dae,
						input=input,
						layer_activation=activation_dictionary,
						layer_name=layer_name,
						unit=i,
						steps=steps,
						alpha=alpha,
						verbose=verbose,
						L2_Decay=L2_Decay,
						Gaussian_Blur=Gaussian_Blur,
						Norm_Crop=Norm_Crop,
						Contrib_Crop=Contrib_Crop,
						)
		dae_rf_ls.append(output.detach().numpy().reshape(28,28))

	## plot the receptive fields
	fig = plt.figure(figsize=(20,8))
	for i in range(32):
		plt.subplot(4,10,i+1)
		plt.imshow(sae_rf_ls[i].reshape(28,28),cmap='binary_r')
		plt.xticks([])
		plt.yticks([])
	plt.savefig(plotpath + 'sae_maxact.pdf',bbox_inches='tight')
	plt.close(fig)

	fig = plt.figure(figsize=(20,8))
	for i in range(32):
		plt.subplot(4,10,i+1)
		plt.imshow(dae_rf_ls[i].reshape(28,28),cmap='binary_r')
		plt.xticks([])
		plt.yticks([])
	plt.savefig(plotpath + 'dae_maxact.pdf',bbox_inches='tight')
	plt.close(fig)

	max_frequency = 18  # Example max frequency (adjust according to your data)
	num_bins = 10 
	bin_edges = np.linspace(0, max_frequency, num_bins + 1)
	plot_bin = plot_binned_psd_comparison(sae_rf_ls, dae_rf_ls, bin_edges,label1='SAE', label2='DAE')
	plot_bin.savefig(plotpath + 'binned_psd_comparison.pdf',bbox_inches='tight')
	plt.close(plot_bin)

	plot = plot_comparison_radial_psd(sae_rf_ls, dae_rf_ls, label1='SAE', label2='DAE')
	plot.savefig(plotpath + 'radial_psd_comparison.pdf',bbox_inches='tight')
	plt.close(plot)

	
