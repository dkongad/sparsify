## import libraries
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import os, sys
import argparse
import time
import pickle
import wandb
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from autoencoder import Autoencoder, VAE
import torch.optim as optim
from solver import  test_vae

def build_dataloaders(batch_size):
	# load the CIFAR10 dataset
	cifar_trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
	cifar_testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.ToTensor())

	print('Number of CIFAR10 train images: {}'.format(len(cifar_trainset)))
	print('Number of CIFAR10 test images: {}'.format(len(cifar_testset)))

	train_loader = DataLoader(cifar_trainset, batch_size=batch_size, shuffle=True, num_workers=8)
	test_loader = DataLoader(cifar_testset, batch_size=batch_size, shuffle=False, num_workers=8)

	return train_loader, test_loader


def build_network(bottleneck_dim, archetecture = 'AE', device='cpu'):
	if archetecture == 'AE':
		n_input = 32*32*3
		n_layers = 3
		n_hidden_ls = [1028,256,bottleneck_dim]
		model = Autoencoder(n_input,n_hidden_ls,n_layers)
	elif archetecture == 'VAE':
		n_input = 32*32*3
		n_layers = 2
		n_hidden_ls = [1028,256]
		model = VAE(n_input,n_hidden_ls,n_layers,bottleneck_dim)
	return model.to(device)
        

def build_optimizer(model, optimizer, learning_rate):
	if optimizer == "sgd":
		optimizer = optim.SGD(model.parameters(),
								lr=learning_rate, momentum=0.9)
	elif optimizer == "adam":
		optimizer = optim.Adam(model.parameters(),
								lr=learning_rate)
	return optimizer


def train_epoch(network, loader, optimizer,architecture, device):
	cumu_loss = 0
	for _, (data, target) in enumerate(loader):
		
		optimizer.zero_grad()
		batch_size = data.size()[0]

		if architecture == 'AE':
			input = data.view(batch_size,-1).to(device)
			# ➡ Forward pass
			encoded, decoded = network(input)
			loss = F.mse_loss(decoded, input)
		elif architecture == 'VAE':
			input = data.view(batch_size,-1).to(device)
			# ➡ Forward pass
			decoded, mu, logvar = network(input)
			loss = F.mse_loss(decoded, input)

		# ⬅ Backward pass + weight update
		loss.backward()
		cumu_loss += loss.item()
		optimizer.step()

		wandb.log({"batch loss": loss.item()})

	return cumu_loss / len(loader)



def sweep_train_and_test(config=None):
	# check if CUDA is available
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	print(device)
	# Initialize a new wandb run
	with wandb.init(config=config):
		# If called by wandb.agent, as below,
		# this config will be set by Sweep Controller
		config = wandb.config

		train_loader, test_loader = build_dataloaders(config.batch_size)
		network = build_network(config.bottleneck_size,config.architecture, device )
		optimizer = build_optimizer(network, config.optimizer, config.learning_rate)

		for epoch in range(config.epochs):
			avg_loss = train_epoch(network, train_loader, optimizer,config.architecture,device)
			wandb.log({"train_loss": avg_loss, "epoch": epoch})   

		# test the trained model
		test_loss, decoded, data = test_vae(network,test_loader,device)
		wandb.log({"test_loss": test_loss})

		# save trained model as pkl
		if config.save_model:
			model_path = os.path.join(config.save_path,'VAE_bottleneck_dim_{}.pkl'.format(config.bottleneck_size))
			with open(model_path, 'wb') as f:
				pickle.dump(network, f)
		

            