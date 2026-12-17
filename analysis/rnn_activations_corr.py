# Description: This file contains the functions to compute the correlation between the activations of the RNNs and the target functions.

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os, sys

import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torch.autograd import Variable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.solver_rnn import *
from src.rnns import CTRNN, RNNNet

if __name__ == '__main__':
	n_rnn = 64
	data_save_path = os.path.expanduser("~") + '/Sparsify_dataout/rnn_ae/checkpoints/rnnSize{}/'.format(n_rnn)
	
	plot_path = os.path.expanduser("~") + '/Sparsify_dataout/rnn_ae/plots/rnnSize{}/'.format(n_rnn)
	if not os.path.exists(data_save_path):
			os.makedirs(data_save_path) 
			
	# Load dataset
	all_mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
	mnist_trainset, mnist_valiset = torch.utils.data.random_split(all_mnist_trainset, [int(0.8*len(all_mnist_trainset)), int(0.2*len(all_mnist_trainset))])
	mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

	print('Number of MNIST train images: {}'.format(len(mnist_trainset)))
	print('Number of MNIST vali images: {}'.format(len(mnist_valiset)))
	print('Number of MNIST test images: {}'.format(len(mnist_testset)))

	batch_size = 256
	train_loader = DataLoader(mnist_trainset, batch_size=batch_size, shuffle=True, num_workers=8)
	vali_loader = DataLoader(mnist_valiset, batch_size=batch_size, shuffle=False, num_workers=8)
	test_loader = DataLoader(mnist_testset, batch_size=batch_size, shuffle=False, num_workers=8)

	# Hyperparameters
	n_input = 28*28 # MNIST data input (img shape: 28*28)
	seq_len = 10
	n_rnn = 64
	n_layers = 0
	n_hidden_ls = [28*28]


	# Load model
	activation_epoch = {}
	n_epochs = 25
	for epoch in range(n_epochs):
		model = RNNNet(n_input,n_layers,n_hidden_ls,n_rnn,n_input)
		optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

		checkpoint = torch.load(data_save_path + 'model_e{}.pt'.format(epoch))
		if checkpoint['epoch'] != epoch:
			print('Incorrect epoch saving: expected e{} | loading e{}'.format(epoch,checkpoint['epoch']))
			continue
		model.load_state_dict(checkpoint['model_state_dict'])
		optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
		
		## activations
		activation = get_activation(model, test_loader,seq_len) #(seq_len, ndata, n_hidden)
		# print('shape of activation', activation.shape)
		activation_epoch[epoch] = activation

	# get labels
	labels = []
	for _,label in test_loader:
		labels.append(label)
	labels = np.concatenate(labels)
	print(labels.shape)

	# Compute correlation
	fig = plt.figure(figsize=(5*3,7*1.6))
	for epoch in range(n_epochs):
		labels_seq = np.repeat(labels,seq_len,axis=0)
		activation = activation_epoch[epoch].reshape(-1,activation.shape[-1]) # (Seq Len, ndata, Hidden size)
		activation_sort_by_label = activation[labels_seq]
		
		corr = np.corrcoef(activation_sort_by_label)
		ax = fig.add_subplot(5,7,epoch+1)
		im = plt.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
		# ax.set_xticks([])
		ax.set_yticks([])
		ax.set_title('Epoch {}'.format(epoch))
		divider = make_axes_locatable(ax)
		cax = divider.append_axes('right', size='5%', pad=0.05)
		fig.colorbar(im, cax=cax, orientation='vertical')

	plt.tight_layout()
