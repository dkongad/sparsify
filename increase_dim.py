import wandb
import random
import numpy as np
import matplotlib.pyplot as plt
import os, sys
from tqdm import tqdm
import argparse

import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.utils import save_image

# import the autoencoder
from autoencoder import Autoencoder
from solver import train, test

# define the model directory
home_dir = os.path.expanduser('~')
model_dir = home_dir+'/sparsify_models/AE/'
if not os.path.exists(model_dir):
	os.makedirs(model_dir)
# check if CUDA is available
use_cuda = torch.cuda.is_available()
print('use_cuda: {}'.format(use_cuda))

# dload the CIFAR10 dataset
cifar_trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
cifar_testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.ToTensor())

print('Number of CIFAR10 train images: {}'.format(len(cifar_trainset)))
print('Number of CIFAR10 test images: {}'.format(len(cifar_testset)))

## define the data loader
batch_size = 128
train_loader = DataLoader(cifar_trainset, batch_size=batch_size, shuffle=True, num_workers=4)
test_loader = DataLoader(cifar_testset, batch_size=batch_size, shuffle=False, num_workers=4)

bottleneck_dim_ls = [2,8,16,32,64,128,256]


for bottleneck_dim in bottleneck_dim_ls:
	n_input = 32*32*3
	n_layers = 3
	n_hidden_ls = [1028,256,bottleneck_dim]
	n_bottleneck = bottleneck_dim
	lr = 1e-4
	epochs = 10
	# start a new wandb run to track this script
	wandb.init(
		# set the wandb project where this run will be logged
		project="Sparsify",
		
		# track hyperparameters and run metadata
		config={
		"learning_rate": lr,
		"optimizer": "Adam",
		"architecture": "Autoencoder",
		"bottleneck_dim": bottleneck_dim,
		"dataset": "CIFAR-10",
		"epochs": epochs,
		}
	)

	## define the model
	model = Autoencoder(n_input,n_hidden_ls,n_layers)
	print(model)

	## define the optimizer
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)

	## start training
	n_epochs = epochs
	train_loss = []
	for epoch in range(n_epochs):
		loss = train(model,train_loader,optimizer,epoch)
		train_loss.append(loss)
		wandb.log({"loss": loss})

	# save the trained model
	
	model_path = os.path.join(model_dir,'autoencoder_bottleneck_dim_{}.pth'.format(bottleneck_dim))
	torch.save(model.state_dict(), model_path)

	# test the trained model
	loss, decoded, test = test(model,test_loader)
	wandb.log({"test_loss": loss})

	wandb.finish()
