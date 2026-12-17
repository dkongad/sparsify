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
model_dir = home_dir+'/sparsify_models/VAE/'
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
	'bottleneck_size': {
        'values': [4,8,16,32,64,128]
        },
	'learning_rate': {
		'values': [1e-4, 1e-5]
		},
	'dataset': {
		'value': 'cifar10'
		},
	'architecture': {
		'value': 'VAE'
		},
	'batch_size': {
		'value': 128
		},
	'epochs': {
		'value': 10
		},
	'optimizer': {
		'value': 'adam'
		},
	'save_model': {
		'value': True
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
