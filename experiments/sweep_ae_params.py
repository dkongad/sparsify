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
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.autoencoder import Autoencoder
from src.solver_wandb import sweep_train_and_test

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
		'value': 'mnist'
		},
	'n_hidden_ls': {
		'values': [ 
					[512,256,32],
					[512,128,32],
					[256,128,32]
					]
		},
	# 'bottleneck_size': {
    #     'values': [2,8,16,32,64,128,256]
    #     },
	'learning_rate': {
		'values': [0.1,5e-2,1e-2,5e-3,1e-3]
		},
		'momentum': {
		'values': [0.9,0.8,0.5,0.2]
		},
	'architecture': {
		'value': 'AE'
		},
	'batch_size': {
		'value': 128
		},
	'epochs': {
		'value': 15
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
