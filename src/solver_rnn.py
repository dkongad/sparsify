## import libraries
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import os, sys
import argparse
import time
from tqdm import tqdm
from src.dim import calculate_dimension

def contrastive_loss(x1, x2, y, margin=2.0):
	'''
	From:	
	https://hackernoon.com/facial-similarity-with-siamese-networks-in-pytorch-9642aa9db2f7
	'''
	diff = torch.abs(x1 - x2)
	diff = torch.pow(diff, 2).sum(1)
	loss = y * diff + (1 - y) * torch.clamp(margin - diff, min=0.0)
	return loss.mean()

def make_contrastive_data(data,labels):
	'''
	From:
	https://hackernoon.com/facial-similarity-with-siamese-networks-in-pytorch-9642aa9db2f7
	'''
	# data: (Batch, h,w)
	# labels: (Batch,)
	# return: (Batch, 2, h,w), (Batch,)
	# data = data.squeeze()
	# labels = labels.squeeze()
	# print('debug: data', data.shape)
	# print('debug: labels', labels.shape

	batch_size,h,w = data.shape
	contrastive_pairs = []
	contrastive_labels = []
	unique_labels = np.unique(labels)
	for label in unique_labels:
		idx = np.where(labels == label)[0]
		data_group = data[idx]
		# make positive pairs within the same group
		positive_pairs = np.array([np.random.choice(data_group, 2, replace=False) for _ in range(len(idx))])
		positive_pairs = positive_pairs.reshape(-1,2,data.shape[-1],data.shape[-2])
		positive_labels = np.ones(len(positive_pairs))

		# make negative pairs across different groups
		data_out_group = data[np.where(labels != label)[0]]
		# randomly select one from group and another out of group
		negative_pairs = np.array([np.random.choice(data_group, 1) + np.random.choice(data_out_group, 1) for _ in range(len(idx))])
		negative_pairs = negative_pairs.reshape(-1,2,data.shape[-1],data.shape[-2])
		negative_labels = np.zeros(len(negative_pairs))

		# concatenate positive and negative pairs
		contrastive_pairs.append(np.concatenate([positive_pairs,negative_pairs],axis=0))
		contrastive_labels.append(np.concatenate([positive_labels,negative_labels],axis=0))

	contrastive_pairs = np.concatenate(contrastive_pairs,axis=0)
	contrastive_labels = np.concatenate(contrastive_labels,axis=0)

	# shuffle the pairs and labels together
	idx = np.random.permutation(len(contrastive_pairs))
	contrastive_pairs = contrastive_pairs[idx]
	contrastive_labels = contrastive_labels[idx]

	return contrastive_pairs, contrastive_labels






def train_contrastive(model,train_loader,optimizer,epoch,device='cpu'):
	model.to(device)
	model.train()
	train_loss = 0


def make_seq_data(data,seq_len=30,method='repeat'):
	'''
	From:
	'''
	# data: (Batch, h,w)
	# seq_len: int
	# return: ( seq_len,Batch, n_in)
	if len(data.shape) > 3:
		data = data.squeeze()
	batch_size,h,w = data.shape
	if method == 'repeat':
		pixel_spread = data.max() - data.min()
		sigma = pixel_spread/10
		additive_noise = np.random.normal(0,sigma,(seq_len,batch_size,h,w))
		data = np.repeat(data[np.newaxis,:,:,:],seq_len,axis=0) + additive_noise
		data = data.reshape(seq_len,batch_size,-1)
	if method == '0noise':
		data = data.reshape(batch_size,-1)
		data = np.repeat(data[np.newaxis,:,:],seq_len,axis=0)
		
	return data.double()


def test(model,test_loader,seq_len,device='cpu'):
	model.eval()
	test_loss = 0
	with torch.no_grad():
		for data, _ in test_loader:
			data = Variable(data)
			input = make_seq_data(data,seq_len).to(device)
			encoded, decoded = model(input)
			test_loss += F.mse_loss(decoded, input, size_average=False).item()
	test_loss /= len(test_loader)
	print('====> Test set loss: {:.4f}'.format(test_loss))
	return test_loss, decoded, data


def train(model,train_loader,vali_loader,seq_len,optimizer,epoch,save_path=None,device='cpu'):
	model.to(device)
	model.train()
	train_loss = 0
	

	rnn_activation = []
	pbar = tqdm(enumerate(train_loader),total=len(train_loader))
	for batch_idx, (data, target) in pbar:
		data = Variable(data) # data: (Batch, h,w)
		optimizer.zero_grad()
		
		#batch_size,w,n_in = data.size()
		# print('debug: data', data.shape)
		input = make_seq_data(data,seq_len).to(device)# input: (Seq Len, Batch, Input size)
		# encoded: (Seq Len, Batch, Hidden size)
		# decoded: (Seq Len, Batch, Input size)
		# print('debug: input', input.dtype)
		model = model.double()
		input = input.double()
		encoded, decoded = model(input)
		rnn_activation.append(encoded.detach().cpu().numpy().reshape(-1,encoded.shape[-1]))
		# dim += calculate_dimension(encoded.detach().cpu().numpy().reshape(-1,encoded.shape[-1]))
		# print('debug: decoded', decoded.shape)
		# print('debug: encoded', encoded.shape)
		input_0noise = make_seq_data(data,seq_len,method='0noise').to(device)
		loss = F.mse_loss(decoded, input_0noise)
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
	# validate 
	vali_loss, decoded, data = test(model,vali_loader,seq_len,device)
	return train_loss, vali_loss, np.concatenate(rnn_activation,axis=0)

def get_activation(model,data_loader,seq_len,device='cpu'):
	model.eval()
	model = model.double()
	all_activation = []
	with torch.no_grad():
		for data, _ in data_loader:
			data = Variable(data)
			input = make_seq_data(data,seq_len).to(device)
			encoded, decoded = model(input) 
			all_activation.append(encoded.detach().cpu().numpy()) # (Seq Len, Batch, Hidden size)
			
			
	return np.concatenate(all_activation,axis=1) # (Seq Len, ndata, Hidden size)
	