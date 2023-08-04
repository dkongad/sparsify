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

def contrastive_loss(x1, x2, y, margin=2.0):
	'''
	From:	
	https://hackernoon.com/facial-similarity-with-siamese-networks-in-pytorch-9642aa9db2f7
	'''
	diff = torch.abs(x1 - x2)
	diff = torch.pow(diff, 2).sum(1)
	loss = y * diff + (1 - y) * torch.clamp(margin - diff, min=0.0)
	return loss.mean()

def create_pairs(loader):
	'''
	Positive and negative pair creation.
	Return a data loader with pairs of images and a label
	'''
	pair_list = []
	for i, (idata, itarget) in enumerate(loader):
		for j, (jdata, jtarget) in enumerate(loader):
			if itarget == jtarget:
				pair_list.append([idata,jdata,1])
			else:
				pair_list.append([idata,jdata,0])
	return pair_list



def train_contrastive(model,train_loader,optimizer,epoch,device='cpu'):
	model.to(device)
	model.train()
	train_loss = 0



	