import numpy as np 
import matplotlib.pyplot as plt
import scipy
import scipy.cluster.hierarchy as sch
import os, sys
import pandas as pd

def calculate_dimension(arr):
	# arr shape (numpatterns, numpixels)
	arr = arr.reshape(arr.shape[0], np.prod(arr.shape[1:]))
	arr_norm = (arr - np.nanmean(arr,axis=0)[None,:])
	s = np.linalg.svd(arr_norm,compute_uv=False)
	w = s**2
	eff_dim = np.sum(w)**2/np.sum(w**2)
	return eff_dim

def cluster_corr(corr_array, inplace=False):
	"""
	Rearranges the correlation matrix, corr_array, so that groups of highly 
	correlated variables are next to eachother 

	Parameters
	----------
	corr_array : pandas.DataFrame or numpy.ndarray
		a NxN correlation matrix 
		
	Returns
	-------
	pandas.DataFrame or numpy.ndarray
		a NxN correlation matrix with the columns and rows rearranged
	"""
	pairwise_distances = sch.distance.pdist(corr_array)
	linkage = sch.linkage(pairwise_distances, method='complete')
	cluster_distance_threshold = pairwise_distances.max()/2
	idx_to_cluster_array = sch.fcluster(linkage, cluster_distance_threshold, 
										criterion='distance')
	idx = np.argsort(idx_to_cluster_array)

	if not inplace:
		corr_array = corr_array.copy()

	if isinstance(corr_array, pd.DataFrame):
		return corr_array.iloc[idx, :].T.iloc[idx, :]
	return corr_array[idx, :][:, idx]


def sorted_corr_matrix(activity_data):
	"""
	Sorts the correlation matrix so that groups of highly correlated variables are next to eachother 
	
	Parameters
	----------
	activity_data : N,D
		
	"""
	corr = np.corrcoef(activity_data.T)
	corr = cluster_corr(corr)
	return corr
