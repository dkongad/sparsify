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
from src.autoencoder import Autoencoder, VAE
from src.rnns import RNNNet
import torch.optim as optim
from src import solver
from src.solver_rnn import make_seq_data, test
from src.dim import calculate_dimension

def build_dataloaders(batch_size, dataset='cifar10'):
	if dataset == 'cifar10':
		# load the CIFAR10 dataset
		all_trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
		trainset, valset = torch.utils.data.random_split(all_trainset, [int(0.8*len(all_trainset)), int(0.2*len(all_trainset))])
		testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.ToTensor())

		print('Number of CIFAR10 train images: {}'.format(len(trainset)))
		print('Number of CIFAR10 validation images: {}'.format(len(valset)))
		print('Number of CIFAR10 test images: {}'.format(len(testset)))
	elif dataset == 'mnist':
		# load the MNIST dataset
		all_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
		trainset, valset = torch.utils.data.random_split(all_trainset, [int(0.8*len(all_trainset)), int(0.2*len(all_trainset))])
		testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

		print('Number of MNIST train images: {}'.format(len(trainset)))
		print('Number of MNIST validation images: {}'.format(len(valset)))
		print('Number of MNIST test images: {}'.format(len(testset)))

	train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=6)
	val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=6)
	test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=6)

	return train_loader, val_loader, test_loader


def build_network(config, architecture = 'AE', device='cpu'):
	if architecture == 'AE':
		if config.dataset == 'cifar10':
			# CIFAR10
			n_input = 32*32*3
		elif config.dataset == 'mnist':
			# MNIST
			n_input = 28*28
		n_hidden_ls = config.n_hidden_ls
		n_layers = len(n_hidden_ls)
		model = Autoencoder(n_input,n_hidden_ls,n_layers)
	elif architecture == 'VAE':
		bottleneck_dim = config.n_hidden_ls[-1]
		n_input = 32*32*3
		n_layers = 2
		n_hidden_ls = [1028,256]
		model = VAE(n_input,n_hidden_ls,n_layers,bottleneck_dim)
	elif architecture == 'RNN-AE':
		bottleneck_dim = config.n_hidden_ls[-1]
		n_input = 28*28
		n_layers = 2
		n_hidden = bottleneck_dim
		model = RNNNet(n_input,n_hidden,n_input)
	return model.to(device)
        

def build_optimizer(model, optimizer, learning_rate,momentum=0.9):
	if optimizer == "sgd":
		optimizer = optim.SGD(model.parameters(),
								lr=learning_rate, momentum=momentum)
	elif optimizer == "adam":
		optimizer = optim.Adam(model.parameters(),
								lr=learning_rate)
	return optimizer


def train_epoch(network, train_loader, vali_loader, optimizer,architecture, device):
	cumu_loss = 0
	dim = 0
	for _, (data, target) in enumerate(train_loader):
		
		optimizer.zero_grad()
		batch_size = data.size()[0]

		if architecture == 'AE':
			input = data.view(batch_size,-1).to(device)
			# ➡ Forward pass
			encoded, decoded = network(input)
			loss = F.mse_loss(decoded, input)
			dim += calculate_dimension(encoded.detach().cpu().numpy().reshape(-1,encoded.shape[-1]))
		elif architecture == 'VAE':
			input = data.view(batch_size,-1).to(device)
			# ➡ Forward pass
			decoded, mu, logvar = network(input)
			loss = F.mse_loss(decoded, input)
			
		elif architecture == 'RNN-AE':
			input = make_seq_data(data).to(device)
			# ➡ Forward pass
			network = network.double()
			input = input.double()
			encoded, decoded = network(input)
			dim += calculate_dimension(encoded.detach().cpu().numpy().reshape(-1,encoded.shape[-1]))
			loss = F.mse_loss(decoded, input)


		# ⬅ Backward pass + weight update
		loss.backward()
		cumu_loss += loss.item()
		optimizer.step()

		wandb.log({"batch loss": loss.item()})
	

	# validation
	vali_loss = 0
	for _, (data, target) in enumerate(vali_loader):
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
		elif architecture == 'RNN-AE':
			input = make_seq_data(data)
			# ➡ Forward pass
			network = network.double()
			input = input.double()
			encoded, decoded = network(input)
			loss = F.mse_loss(decoded, input)
		vali_loss += loss.item()

	return cumu_loss / len(train_loader), vali_loss / len(vali_loader), dim/len(train_loader)



def sweep_train_and_test(config=None):
	# check if CUDA is available
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	print(device)
	# Initialize a new wandb run
	with wandb.init(config=config):
		# If called by wandb.agent, as below,
		# this config will be set by Sweep Controller
		config = wandb.config

		train_loader,vali_loader, test_loader = build_dataloaders(config.batch_size, config.dataset)
		network = build_network(config,config.architecture, device )
		optimizer = build_optimizer(network,config.optimizer, config.learning_rate,config.momentum)

		for epoch in range(config.epochs):
			avg_train_loss, avg_vali_loss, dim = train_epoch(network, train_loader,vali_loader, optimizer,config.architecture,device)
			wandb.log({"train_loss": avg_train_loss, "epoch": epoch})   
			wandb.log({"vali_loss": avg_vali_loss, "epoch": epoch})
			wandb.log({"dimension": dim, "epoch": epoch})

		# test the trained model
		if config.architecture == 'VAE':
			test_loss, decoded, data = solver.test_vae(network,test_loader,device)
		elif config.architecture == 'RNN-AE':
			seq_len = 30
			test_loss, decoded, data = test(network,test_loader,seq_len,device)
		elif config.architecture == 'AE':
			test_loss, decoded, data = solver.test(network,test_loader,device)

		wandb.log({"test_loss": test_loss})

		# save trained model as pkl
		if config.save_model:
			model_path = os.path.join(config.save_path,'{}_bottleneck_dim_{}.pkl'.format(config.architecture,config.bottleneck_size))
			with open(model_path, 'wb') as f:
				pickle.dump(network, f)
		

            