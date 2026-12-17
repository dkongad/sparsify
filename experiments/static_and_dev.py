#%% import packages
import numpy as np
import matplotlib.pyplot as plt
import os, sys
from tqdm import tqdm
import argparse
from datetime import datetime

import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.utils import save_image


# import the autoencoder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.autoencoder import Autoencoder
from src.solver import train_vali_all_epochs, dev_train_vali_all_epochs, test

#%% basic settings
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

run_id = datetime.today().strftime("%Y-%m-%d_%H-%M-%S")
save_path = os.getenv("HOME") + '/sparsify_models/AE/' +run_id +'/'
print('save_path',save_path)
if not os.path.exists(save_path):
	os.makedirs(save_path)
	print('Directory created:', save_path)

# 
all_params = {
	# data
	'dataset': 'cifar10',
	# model
	'architecture': 'AE',
	'n_input' : 32*32*3 , # 32*32*3 for CIFAR10
	'n_hidden_ls': [2056,1028,256,64],
	'n_layers': len([2056,1028,256,64]),
	# training
	'optimizer' : 'SGD',
	'learning_rate': 1e-3,
	'momentum': 0.9,
	'batch_size': 128,
	'epochs': 10,
	# evaluation
	'loss': 'MSE',
	# save
	'save': True,
	'save_path': save_path
	}



#%% load dataset
cifar_trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
cifar_testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.ToTensor())

print('Number of CIFAR10 train images: {}'.format(len(cifar_trainset)))
print('Number of CIFAR10 test images: {}'.format(len(cifar_testset)))

## define the data loader
batch_size = 128
train_loader = DataLoader(cifar_trainset, batch_size=batch_size, shuffle=True, num_workers=6)
test_loader = DataLoader(cifar_testset, batch_size=batch_size, shuffle=False, num_workers=6)

#%% define static model
n_input = 32*32*3
n_layers = 4
n_hidden_ls = [2056,1028,256,64]

model = Autoencoder(n_input,n_hidden_ls,n_layers)
print(model)

## define the optimizer 
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3,momentum=0.9)

#%% train static model
n_epochs = 10
train_losses, vali_losses, *_ = train_vali_all_epochs(model,train_loader,test_loader,optimizer,n_epochs,device,save_path=save_path+'Static/')

# plot the training and validation losses
fig = plt.figure()
plt.plot(train_losses,label='train loss')
plt.plot(vali_losses,label='validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(save_path+'Static/loss.png')
plt.close(fig)

#%% test the static model
loss, decoded, test = test(model,test_loader,device)

# ## plot the reconstructed images
fig = plt.figure(figsize=(20,4))
for i in range(10):
    plt.subplot(2,10,i+1)
    plt.imshow(np.transpose(test[i].numpy(),(1,2,0)))
    plt.axis('off')

    plt.subplot(2,10,i+11)
    plt.imshow(np.transpose(decoded[i].detach().numpy().reshape(3,32,32),(1,2,0)))
    plt.axis('off')
    
plt.savefig(save_path+'Static/reconstructed_images.png')
#%% define dev model
model = Autoencoder(n_input,n_hidden_ls,n_layers)
size_ls = [4,10,16,32,64]

## train dev model
train_loss, test_loss, *_ = dev_train_vali_all_epochs(model,size_ls,'cell_division',\
                                                  train_loader,test_loader,optimizer,n_epochs,device,save_path=save_path+'Dev/{}/'.format('cell_division'))

# plot the training losses
train_loss_all = np.load(save_path + 'Dev/' + 'all_train_losses.npy')
fig = plt.figure()
plt.plot(np.concatenate(train_loss_all))
plt.xlabel('Batch')
plt.ylabel('Loss')
plt.savefig(save_path+'Dev/all_train_losses.png')
plt.close(fig)



