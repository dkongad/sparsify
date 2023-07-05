## import libraries
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import matplotlib.pyplot as plt
import os, sys
import argparse
import time
from tqdm import tqdm

## deinfe the autoencoder
class Autoencoder(nn.Module):
	## initialization
	def __init__(self,n_input,n_hidden_ls,n_layers):
		super(Autoencoder,self).__init__()
		self.encoder = nn.Sequential()
		self.decoder = nn.Sequential()

		for i in range(n_layers):
			if i == 0:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_input,n_hidden_ls[i]))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],n_hidden_ls[n_layers-i-2]))
			elif i == n_layers-1:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden_ls[i-1],n_hidden_ls[i]))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],n_input))
			else:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden_ls[i-1],n_hidden_ls[i]))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],n_hidden_ls[n_layers-i-2]))


		
	## forward propagation
	def forward(self,x):
		encoded = self.encoder(x)
		decoded = self.decoder(encoded)
		return encoded, decoded


class ConvAutoencoder(nn.Module):
	def __init__(self):
		super(ConvAutoencoder,self).__init__()
		self.encoder = nn.Sequential(
			nn.Conv2d(1,16,3,stride=3,padding=1),
			nn.ReLU(True),
			nn.MaxPool2d(2,stride=2),
			nn.Conv2d(16,8,3,stride=2,padding=1),
			nn.ReLU(True),
			nn.MaxPool2d(2,stride=1)
		)
		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(8,16,3,stride=2),
			nn.ReLU(True),
			nn.ConvTranspose2d(16,8,5,stride=3,padding=1),
			nn.ReLU(True),
			nn.ConvTranspose2d(8,1,2,stride=2,padding=1),
			nn.Tanh()
		)
	def forward(self,x):
		encoded = self.encoder(x)
		decoded = self.decoder(encoded)
		return encoded, decoded


class VAE(nn.Module):
	def __init__(self):
		super(VAE,self).__init__()
		self.fc1 = nn.Linear(784,400)
		self.fc21 = nn.Linear(400,20)
		self.fc22 = nn.Linear(400,20)
		self.fc3 = nn.Linear(20,400)
		self.fc4 = nn.Linear(400,784)

	def encode(self,x):
		h1 = F.relu(self.fc1(x))
		return self.fc21(h1), self.fc22(h1)


	def reparameterize(self,mu,logvar):
		if self.training:
			std = logvar.mul(0.5).exp_()
			eps = Variable(std.data.new(std.size()).normal_())
			return eps.mul(std).add_(mu)
		else:
			return mu

	def decode(self,z):
		h3 = F.relu(self.fc3(z))
		return F.sigmoid(self.fc4(h3))


	def forward(self,x):
		mu, logvar = self.encode(x.view(-1,784))
		z = self.reparameterize(mu,logvar)
		return self.decode(z), mu, logvar	







## define the training function
def train(model,train_loader,optimizer,epoch):
	model.train()
	train_loss = 0

	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data)
		optimizer.zero_grad()
		batch_size = data.size()[0]
		input = data.view(batch_size,-1)
		encoded, decoded = model(input)
		loss = F.mse_loss(decoded, input)
		loss.backward()
		train_loss += loss.item()
		optimizer.step()
		pbar.set_description('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
			epoch, batch_idx * len(data), len(train_loader.dataset),
			100. * batch_idx / len(train_loader),
			loss.item() / len(data)))
	train_loss /= len(train_loader)
	print('====> Epoch: {} Average loss: {:.4f}'.format(
		epoch, train_loss))
	return train_loss

## define the testing function
def test(model,test_loader):
	model.eval()
	test_loss = 0
	for data, _ in test_loader:
		data = Variable(data, volatile=True)

		input = data.view(data.size(0), -1)
		encoded, decoded = model(input)
		test_loss += F.mse_loss(decoded, input, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded
