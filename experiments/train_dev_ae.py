import numpy as np
import matplotlib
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

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Process arguments")
	# Use nargs='+' to accept a list of values
	parser.add_argument('--dae_sizes', nargs='+', type=int, required=True, help='A list of DAE bottleneck sizes')
	parser.add_argument('--job_id', type=str, default=15, help='Job id')
	args = parser.parse_args()
	dae_size_ls = args.dae_sizes


	print(f"DAE bottleneck sizes: {dae_size_ls}")
	# set font size
	matplotlib.rcParams.update({'font.size': 16})
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print('Using device:', device)

	run_id = datetime.today().strftime("%Y-%m-%d_") + args.job_id
	save_path = os.getenv("HOME") + '/sparsify_models/AE/MNIST/' +run_id +'/'
	plot_path = os.getenv("HOME") + '/sparsify_plots/loss/' +run_id +'/'
	print(save_path)
	if not os.path.exists(plot_path):
		os.makedirs(plot_path)

	## load the data
	# dload the CIFAR10 dataset
	trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
	testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

	print('Number of train images: {}'.format(len(trainset)))
	print('Number of test images: {}'.format(len(testset)))

	## define the data loader
	batch_size = 128
	train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
	test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

	## define the model
	n_input = 28*28 #32*32*3 cifar10
	n_layers = 3
	n_hidden_ls = [512,256,32]
	n_epochs = 47

	print('------------SAE------------')
	sae = Autoencoder(n_input,n_hidden_ls,n_layers)
	print(sae)
	## define the optimizer 
	optimizer = torch.optim.SGD(sae.parameters(), lr=1e-1,momentum=0.9)

	## train the model
	
	sae_train_losses, sae_vali_losses,sae_all_trainloss = train_vali_all_epochs(sae,train_loader,test_loader,optimizer,n_epochs,device,save_path=save_path+'Static/')
	sae_loss, sae_decoded, sae_test = test(sae,test_loader,device)

	# ## plot the reconstructed images
	plt.figure(figsize=(20,4))
	for i in range(10):
		plt.subplot(2,10,i+1)
		plt.imshow(np.transpose(sae_test[i].numpy(),(1,2,0)),cmap='gray')
		plt.axis('off')

		plt.subplot(2,10,i+11)
		plt.imshow(np.transpose(sae_decoded[i].detach().numpy().reshape(1,28,28),(1,2,0)),cmap='gray')
		plt.axis('off')
	plt.savefig(plot_path+'sae_reconstructed_images.png')

	## plot the loss
	plt.figure(figsize=(4,4))
	plt.plot(sae_train_losses,label='Training')
	plt.plot(sae_vali_losses,label='Validation')
	plt.legend()
	plt.savefig(plot_path+'sae_loss.png',bbox_inches='tight')
	plt.close()



	print('------------DAE------------')
	dae = Autoencoder(n_input,n_hidden_ls,n_layers)
	# dae_size_ls = [4,10,16,32]
	manner = 'cell_division'

	dae_train_loss, dae_test_loss, dae_all_trainloss, dae = dev_train_vali_all_epochs(dae,dae_size_ls,manner,train_loader,test_loader,\
		optimizer,n_epochs,device,save_path=save_path+'Dev/{}/'.format(manner))

	## plot the loss
	plt.figure(figsize=(4,4))
	plt.plot(dae_train_loss,label='Training')
	plt.plot(dae_test_loss,label='Validation')
	plt.legend()
	plt.savefig(plot_path+'dae_loss.png',bbox_inches='tight')
	plt.close()

	## reconstrction
	dae_loss, dae_decoded, dae_test = test(dae,test_loader,device)

	## plot the reconstructed images
	plt.figure(figsize=(20,4))
	for i in range(10):
		plt.subplot(2,10,i+1)
		plt.imshow(np.transpose(dae_test[i].numpy(),(1,2,0)),cmap='gray')
		plt.axis('off')

		plt.subplot(2,10,i+11)
		plt.imshow(np.transpose(dae_decoded[i].detach().numpy().reshape(1,28,28),(1,2,0)),cmap='gray')
		plt.axis('off')
	plt.savefig(plot_path+'dae_reconstructed_images.png')
	plt.close()

	## compare train loss
	plt.figure(figsize=(4,4))
	plt.plot(np.concatenate(sae_all_trainloss),label='SAE')
	plt.plot(np.concatenate(dae_all_trainloss),label='DAE')
	plt.legend()
	plt.title('DAE {}'.format(str(dae_size_ls)))
	plt.savefig(plot_path+'compare_trainloss.png',bbox_inches='tight')
	plt.close()

	## compare vali loss
	plt.figure(figsize=(4,4))
	plt.plot(sae_vali_losses,label='SAE')
	plt.plot(dae_test_loss,label='DAE')
	plt.legend()
	plt.title('DAE {}'.format(str(dae_size_ls)))
	plt.savefig(plot_path+'compare_valiloss.png',bbox_inches='tight')
	plt.close()

	# compare test loss
	plt.figure(figsize=(4,4))
	plt.bar(['SAE','DAE'],[sae_loss,dae_loss])
	plt.title('DAE {}'.format(str(dae_size_ls)))
	plt.savefig(plot_path+'compare_testloss.png',bbox_inches='tight')
	plt.close()

	print('SAE test Loss: {}'.format(sae_loss))
	print('DAE test Loss: {}'.format(dae_loss))
	print('DAE sizes: {}'.format(dae_size_ls))
	print('Done')



