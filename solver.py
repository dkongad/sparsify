## import libraries
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import os, sys
import argparse
import time
from tqdm import tqdm



## define the training function
def train(model,train_loader,optimizer,epoch,device):
	model.to(device)
	model.train()
	train_loss = 0

	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data)
		optimizer.zero_grad()
		batch_size = data.size()[0]
		input = data.view(batch_size,-1).to(device)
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
def test(model,test_loader,device):
	model.eval()
	test_loss = 0
	for data, _ in test_loader:
		data = Variable(data, volatile=True).to(device)

		input = data.view(data.size(0), -1)
		encoded, decoded = model(input)
		test_loss += F.mse_loss(decoded, input, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded, data


## define training function for convolutional autoencoder
def train_conv(model,train_loader,optimizer,epoch):
	model.train()
	train_loss = 0

	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data)
		optimizer.zero_grad()
		# print('debug data shape',data.shape)
		encoded, decoded = model(data)
		# print('debug decoded shape',decoded.shape)
		# print('debug encoded shape',encoded.shape)
		loss = F.mse_loss(decoded, data)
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

## define testing function for convolutional autoencoder
def test_conv(model,test_loader):
	model.eval()
	test_loss = 0
	for data, _ in test_loader:
		data = Variable(data, volatile=True)
		encoded, decoded = model(data)
		test_loss += F.mse_loss(decoded, data, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded,data


def train_vae(model,train_loader,optimizer,epoch):
	model.train()
	train_loss = 0

	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data)
		optimizer.zero_grad()
		# print('debug data shape',data.shape)
		batch_size = data.size()[0]
		input = data.view(batch_size,-1)
		decoded, mu, logvar = model(input)
		# print('debug decoded shape',decoded.shape)
		# print('debug encoded shape',encoded.shape)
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

def test_vae(model,test_loader,device='cpu'):
	model.eval()
	test_loss = 0
	for data, _ in test_loader:
		with torch.no_grad():
			input = data.view(data.size(0), -1).to(device)
			decoded, mu, logvar = model(input)
			test_loss += F.mse_loss(decoded, input, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded,data