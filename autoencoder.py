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

## deinfe the autoencoder
class Autoencoder(nn.Module):
	## initialization
	def __init__(self,n_input,n_hidden,n_output,n_layers):
		super(Autoencoder,self).__init__()
		self.encoder = nn.Sequential()
		self.decoder = nn.Sequential()
		for i in range(n_layers):
			if i == 0:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_input,n_hidden))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden,n_input))
			elif i == n_layers-1:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden,n_output))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_output,n_hidden))
			else:
				self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden,n_hidden))
				self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden,n_hidden))


		
	## forward propagation
	def forward(self,x):
		encoded = self.encoder(x)
		decoded = self.decoder(encoded)
		return encoded, decoded
	
## define the training function
def train(model,train_loader,optimizer,epoch):
	model.train()
	train_loss = 0
	for batch_idx, (data, _) in enumerate(train_loader):
		data = Variable(data)
		optimizer.zero_grad()
		encoded, decoded = model(data)
		loss = F.mse_loss(decoded, data)
		loss.backward()
		train_loss += loss.data[0]
		optimizer.step()
		if batch_idx % 100 == 0:
			print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
			epoch, batch_idx * len(data), len(train_loader.dataset),
			100. * batch_idx / len(train_loader),
			loss.data[0] / len(data)))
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
		encoded, decoded = model(data)
		test_loss += F.mse_loss(decoded, data, size_average=False).data[0]
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss
