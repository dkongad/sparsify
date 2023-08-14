import numpy as np 
import matplotlib.pyplot as plt
import os, sys

def calculate_dimension(arr):
	# arr shape (numpatterns, numpixels)
	arr = arr.reshape(arr.shape[0], np.prod(arr.shape[1:]))
	arr_norm = (arr - np.nanmean(arr,axis=0)[None,:])
	s = np.linalg.svd(arr_norm,compute_uv=False)
	w = s**2
	eff_dim = np.sum(w)**2/np.sum(w**2)
	return eff_dim