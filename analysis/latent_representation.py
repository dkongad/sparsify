import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os, sys
import pickle
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# load model
home = os.path.expanduser('~')
model_path = os.path.join(home, "sparsify_models", "RNNAE") + "/"
model = pickle.load(open(model_path + "RNN-AE_bottleneck_dim_4.pkl", "rb"))

# load data
batch_size = 128
trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

print('Number of MNIST train images: {}'.format(len(trainset)))
print('Number of MNIST test images: {}'.format(len(testset)))

train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=12)
test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=12)

# get the latent representation and labels
latent_train = []
latent_test = []

for i, (x, _) in enumerate(train_loader):
	x = x.view(-1, 28*28)
	latent_train.append(model.encode(x).detach().numpy())
	
for i, (x, _) in enumerate(test_loader):
	x = x.view(-1, 28*28)
	latent_test.append(model.encode(x).detach().numpy())
	
latent_train = np.concatenate(latent_train, axis=0)
latent_test = np.concatenate(latent_test, axis=0)

