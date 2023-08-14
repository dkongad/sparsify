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
from dim import calculate_dimension

def contrastive_loss(x1, x2, y, margin=2.0):
	'''
	From:	
	https://hackernoon.com/facial-similarity-with-siamese-networks-in-pytorch-9642aa9db2f7
	'''
	diff = torch.abs(x1 - x2)
	diff = torch.pow(diff, 2).sum(1)
	loss = y * diff + (1 - y) * torch.clamp(margin - diff, min=0.0)
	return loss.mean()


def train_contrastive(model,train_loader,optimizer,epoch,device='cpu'):
	model.to(device)
	model.train()
	train_loss = 0


def train(model,train_loader,optimizer,epoch,device='cpu'):
	model.to(device)
	model.train()
	train_loss = 0
	dim = 0

	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data) # data: (Batch, h,w)
		optimizer.zero_grad()
		
		#batch_size,w,n_in = data.size()
		# print('debug: data', data.shape)
		input = torch.squeeze(data).swapaxes(0,1).to(device)# input: (Seq Len, Batch, Input size)
		# encoded: (Seq Len, Batch, Hidden size)
		# decoded: (Seq Len, Batch, Input size)
		encoded, decoded = model(input)
		dim += calculate_dimension(encoded.detach().cpu().numpy().reshape(-1,encoded.shape[-1]))
		# print('debug: decoded', decoded.shape)
		# print('debug: encoded', encoded.shape)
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
	return train_loss, dim/len(train_loader)

def test(model,test_loader,device='cpu'):
	model.eval()
	test_loss = 0
	for data, _ in test_loader:
		data = Variable(data, volatile=True).to(device)

		input = torch.squeeze(data).swapaxes(0,1)
		encoded, decoded = model(input)
		test_loss += F.mse_loss(decoded, input, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded, data



	