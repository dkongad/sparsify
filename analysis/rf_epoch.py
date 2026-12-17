import numpy as np
import matplotlib.pyplot as plt
import os, sys
import scipy
from tqdm import tqdm
import argparse
from matplotlib.backends.backend_pdf import PdfPages

import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.utils import save_image


# import the autoencoder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.autoencoder import Autoencoder
from src.solver import *
from src.receptive_field import get_RF_linear

sys.path.append(os.path.expanduser('~') + '/Activation-Maximization')
import act_max_util as amu



if __name__ == "__main__":
	## paths
	run_id = '2024-09-24_105997'
	modelpath = os.path.expanduser('~') + '/sparsify_models/AE/MNIST/{}/'.format(run_id)
	plotpath = os.path.expanduser('~') + '/sparsify_plots/RF/{}/'.format(run_id)
	if not os.path.exists(plotpath):
		os.makedirs(plotpath)

	## define model params
	n_input = 28*28#32*32*3
	n_layers = 3
	n_hidden_ls = [512,256,32]

	# load dataset
	trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
	testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
	print('Number of MNIST train images: {}'.format(len(trainset)))
	print('Number of MNIST test images: {}'.format(len(testset)))
	batch_size = 128
	train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
	test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

	pp_sae = PdfPages(plotpath + 'sae_rf_epochs.pdf')
	pp_dae = PdfPages(plotpath + 'dae_rf_epochs.pdf')
	epoch_ls = np.arange(1,47,1)
	size_each_epoch = np.load(modelpath + 'Dev/cell_division/size_each_epoch.npy')
	print('size each epoch:',size_each_epoch)
	rf_dae_dict = {}
	rf_sae_dict = {}
	for epoch in epoch_ls:
		print('-------------Epoch {}--------------'.format(epoch))
		sae = Autoencoder(n_input,n_hidden_ls,n_layers)
		sae_weights = torch.load(modelpath + 'Static/model_weights_epoch{}.pth'.format(epoch-1))
		sae.load_state_dict(sae_weights)

		
		n_hidden_dev = size_each_epoch[epoch-1]
		n_hidden_ls_dev = [512,256,n_hidden_dev]
		dae = Autoencoder(n_input,n_hidden_ls_dev,n_layers)
		dae_weights = torch.load(modelpath + 'Dev/cell_division/model_weights_epoch{}.pth'.format(epoch-1))
		dae.load_state_dict(dae_weights)

		# get RF
		data = torch.randn(28, 28)
		data = data.unsqueeze(0)
		input = data.view(data.size(0), -1)
		input.requires_grad_(True)
		print(input.shape)

		activation_dictionary = {}
		layer_name = 'bottle_neck'
		sae.encoder.encoder_3.register_forward_hook(amu.layer_hook(activation_dictionary, layer_name))
		steps = 100                 # perform 100 iterations
		unit = 0                 # flamingo class of Imagenet
		alpha = torch.tensor(100)   # learning rate (step size) 
		verbose = False              # print activation every step
		L2_Decay = True             # enable L2 decay regularizer
		Gaussian_Blur = False        # enable Gaussian regularizer
		Norm_Crop = False            # enable norm regularizer
		Contrib_Crop = False         # enable contribution regularizer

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

		rf_sae_dict[str(epoch)] = np.array(sae_rf_ls)
		fig = plt.figure(figsize=(20,14))
		for i in range(32):	
			ax = fig.add_subplot(5,7,i+1)
			if i == 0:
				ax.set_title('Epoch {}'.format(epoch))
			im = ax.imshow(sae_rf_ls[i].reshape(28,28),cmap='binary_r')
			ax.set_xticks([])
			ax.set_yticks([])
			plt.colorbar(im, ax=ax)
		pp_sae.savefig(fig)
		plt.close(fig)

		print("--SAE done--")

		activation_dictionary = {}
		layer_name = 'bottle_neck'
		dae.encoder.encoder_3.register_forward_hook(amu.layer_hook(activation_dictionary, layer_name))


		dae_rf_ls = []
		for i in range(n_hidden_dev):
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

		rf_dae_dict[str(epoch)] = np.array(dae_rf_ls)
		fig = plt.figure(figsize=(20,14))
		for i in range(n_hidden_dev):
			ax = fig.add_subplot(5,7,i+1)
			if i == 0:
				ax.set_title('Epoch {} unit{}'.format(epoch,i))
			else:
				ax.set_title(str(i))
			im = ax.imshow(dae_rf_ls[i].reshape(28,28),cmap='binary_r')
			ax.set_xticks([])
			ax.set_yticks([])
			plt.colorbar(im, ax=ax)
		pp_dae.savefig(fig)
		plt.close(fig)
		print("--DAE done--")
		
	pp_sae.close()
	pp_dae.close()
	np.save(modelpath + 'sae_rf_epoch.npy',rf_sae_dict)
	np.save(modelpath + 'dae_rf_epoch.npy',rf_dae_dict)
	print('Done')



		


