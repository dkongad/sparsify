import wandb
import random
import numpy as np
import matplotlib.pyplot as plt
import os, sys
from tqdm import tqdm
import pickle
import argparse

import torch
import torchvision
from torch.autograd import Variable
from torchvision.utils import save_image

# import the autoencoder
from autoencoder import Autoencoder
from solver_wandb import sweep_train_and_test

# define the model directory
home_dir = os.path.expanduser('~')
model_dir = home_dir+'/sparsify_models/AE/param_sweep/'
if not os.path.exists(model_dir):
	os.makedirs(model_dir)


# create a sweep
sweep_config = {
    'method': 'grid'
    }
metric = {
    'name': 'test_loss',
    'goal': 'minimize'   
    }
sweep_config['metric'] = metric
parameters_dict = {
	'dataset': {
		'value': 'cifar10'
		},
	'n_hidden_ls': {
		'values': [ 
					[2056,1028,256,64],
					[2056,1028,512,64],
					[2056,1028,512,128,64]
					]
		},
	# 'bottleneck_size': {
    #     'values': [2,8,16,32,64,128,256]
    #     },
	'learning_rate': {
		'values': [0.1,1e-2,6e-3,4e-3,2e-3,1e-3]
		},
	'architecture': {
		'value': 'AE'
		},
	'batch_size': {
		'value': 128
		},
	'epochs': {
		'value': 10
		},
	'optimizer': {
		'value': 'sgd'
		},
	'save_model': {
		'value': False
		},
	'save_path': {
		'value': model_dir
		}
    }
sweep_config['parameters'] = parameters_dict

sweep_id = wandb.sweep(sweep_config, project="Sparsify")
# sweep_id = 'glgd2nvb'
wandb.agent(sweep_id, sweep_train_and_test,project="Sparsify")


wandb.finish()
