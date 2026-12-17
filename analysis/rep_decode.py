import numpy as np
import matplotlib  
import matplotlib.pyplot as plt
import os, sys
import scipy
from tqdm import tqdm
import argparse
import random
from scipy.stats import mannwhitneyu

import torch
import torchvision
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader,TensorDataset
from torch.autograd import Variable
from torchvision.utils import save_image

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# import the autoencoder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.autoencoder import Autoencoder
from src.solver import *
from analysis.get_rf import find_last_epoch

def create_dataloaders(data, labels, batch_size=32, test_size=0.2):
    # Ensure memory-efficient data types
    data = data.astype(np.float32)
    labels = labels.astype(np.int64)  # PyTorch requires labels to be of type int64

    # Convert data and labels to torch tensors
    data_tensor = torch.tensor(data)
    labels_tensor = torch.tensor(labels)

    # Create a TensorDataset
    dataset = TensorDataset(data_tensor, labels_tensor)

    # Split dataset into training and testing datasets
    train_size = int((1 - test_size) * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    # Create DataLoader for training and testing sets
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

# Flatten the data into a single array for SVM (since scikit-learn works with numpy arrays, not DataLoaders)
def flatten_loader(loader):
	data_list = []
	labels_list = []

	for batch_data, batch_labels in loader:
		data_list.append(batch_data.numpy())
		labels_list.append(batch_labels.numpy())

	# Concatenate batches into a single array
	data_array = np.concatenate(data_list, axis=0)
	labels_array = np.concatenate(labels_list, axis=0)

	return data_array, labels_array

# Define a simple MLP classifier
class MLPClassifier(nn.Module):
	def __init__(self, input_dim, num_classes):
		super(MLPClassifier, self).__init__()
		self.fc1 = nn.Linear(input_dim, 128)
		self.fc2 = nn.Linear(128, num_classes)

	def forward(self, x):
		x = torch.relu(self.fc1(x))
		x = self.fc2(x)  # No softmax here as we use CrossEntropyLoss
		return x

# Train the model
def train_model(model, train_loader, criterion, optimizer, num_epochs=10):
	model.train()  # Set model to training mode
	acc_ls = []
	for epoch in range(num_epochs):
		running_loss = 0.0
		correct = 0
		total = 0
		
		for batch_data, batch_labels in train_loader:
			# Move tensors to the default device (GPU if available)
			batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
			
			# Zero the gradients
			optimizer.zero_grad()

			# Forward pass
			outputs = model(batch_data)
			loss = criterion(outputs, batch_labels)

			# Backward pass and optimize
			loss.backward()
			optimizer.step()

			# Accumulate loss and accuracy
			running_loss += loss.item()
			_, predicted = torch.max(outputs.data, 1)
			total += batch_labels.size(0)
			correct += (predicted == batch_labels).sum().item()
		
		epoch_loss = running_loss / len(train_loader)
		epoch_acc = 100 * correct / total
		acc_ls.append(epoch_acc)

		print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
	return acc_ls

# Evaluate the model
def evaluate_model(model, test_loader):
	model.eval()  # Set model to evaluation mode
	correct = 0
	total = 0
	with torch.no_grad():  # No need to compute gradients for evaluation
		for batch_data, batch_labels in test_loader:
			# Move tensors to the default device
			batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)

			# Forward pass
			outputs = model(batch_data)
			_, predicted = torch.max(outputs.data, 1)
			total += batch_labels.size(0)
			correct += (predicted == batch_labels).sum().item()

	accuracy = 100 * correct / total
	print(f'Accuracy of the model on the test set: {accuracy:.2f}%')
	return accuracy

def train_svm(train_loader, subset_ratio=0.01):
	# Flatten the DataLoader to numpy arrays
	train_data, train_labels = flatten_loader(train_loader)

	# Number of samples to select
	n_samples = int(len(train_data) * subset_ratio)

	# Randomly select a subset of data and labels
	subset_indices = random.sample(range(len(train_data)), n_samples)
	subset_data = train_data[subset_indices]
	subset_labels = train_labels[subset_indices]

	print(f"Training SVM on {n_samples} samples (subset ratio: {subset_ratio * 100:.2f}%)")

	# Train an SVM classifier on the subset
	svm_model = SVC(kernel='linear', decision_function_shape='ovr')  # One-vs-Rest strategy
	svm_model.fit(subset_data, subset_labels)

	return svm_model

# Evaluate SVM model
def evaluate_svm(model, test_loader):
	# Flatten the test loader into numpy arrays
	test_data, test_labels = flatten_loader(test_loader)

	# Predict using the SVM model
	predictions = model.predict(test_data)

	# Calculate accuracy and print classification report
	accuracy = accuracy_score(test_labels, predictions)
	print(f"SVM Accuracy: {accuracy * 100:.2f}%")
	print("\nClassification Report:\n", classification_report(test_labels, predictions))



if __name__ == "__main__":
	## set ploting parameters
	# fontsize 
	matplotlib.rcParams.update({'font.size': 16})


	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	# Load model 
	modelpath = os.path.expanduser('~') + '/sparsify_models/AE/MNIST/2024-09-24_105997/'
	plotpath = os.path.expanduser('~') + '/sparsify_plots/RF/decode/'
	if not os.path.exists(plotpath):
		os.makedirs(plotpath)

	## define the model
	n_input = 28*28#32*32*3
	n_layers = 3
	n_hidden_ls = [512,256,32]

	sae = Autoencoder(n_input,n_hidden_ls,n_layers)
	dae = Autoencoder(n_input,n_hidden_ls,n_layers)

	epoch = find_last_epoch(modelpath + 'Static/')
	print('Loading model weights from epoch', epoch)

	sae_weights = torch.load(modelpath + 'Static/model_weights_epoch{}.pth'.format(epoch))
	sae.load_state_dict(sae_weights)

	dae_weights = torch.load(modelpath + 'Dev/cell_division/model_weights_epoch{}.pth'.format(epoch))
	dae.load_state_dict(dae_weights)

	# load dataset
	trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
	testset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

	print('Number of MNIST train images: {}'.format(len(trainset)))
	print('Number of MNIST test images: {}'.format(len(testset)))

	batch_size = 128
	train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=1)
	test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=1)

	## get the latent representation
	sreps = []
	labels = []
	sae.eval()
	test_loss = 0
	with torch.no_grad():
		for data, l in test_loader:
			data = Variable(data, volatile=True).to(device)
			labels.append(l.detach().numpy())
			input = data.view(data.size(0), -1)
			encoded, decoded = sae(input)
			test_loss += F.mse_loss(decoded, input).item()
			sreps.append(encoded.detach().numpy())
		test_loss /= len(test_loader)
		print('====> SAE Test set loss: {:.4f}'.format(test_loss))	
	
	dreps = []
	dae.eval()
	test_loss = 0
	with torch.no_grad():
		for data, _ in test_loader:
			data = Variable(data, volatile=True).to(device)
			input = data.view(data.size(0), -1)
			encoded, decoded = dae(input)
			test_loss += F.mse_loss(decoded, input).item()
			dreps.append(encoded.detach().numpy())
		test_loss /= len(test_loader)
		print('====> DAE Test set loss: {:.4f}'.format(test_loss))

	sreps = np.concatenate(sreps)
	dreps = np.concatenate(dreps)
	labels= np.concatenate(labels)
	
	## Create DataLoaders for the representations
	strain_loader, stest_loader = create_dataloaders(sreps, labels)
	dtrain_loader, dtest_loader = create_dataloaders(dreps, labels)
	del sreps, dreps

	
	# Initialize the model, loss function, and optimizer
	print('----------------MLP for SAE representations---------------')
	n_dim = 32 
	num_classes = 10
	nepochs = 35

	acc_train_sae_ls = []
	acc_test_sae_ls = []
	for _ in range(10):
		model = MLPClassifier(input_dim=n_dim, num_classes=num_classes).to(device)
		criterion = nn.CrossEntropyLoss()
		optimizer = optim.Adam(model.parameters(), lr=0.001)
		# Train the model
		acc_sae = train_model(model, strain_loader, criterion, optimizer, num_epochs=nepochs)
		acc_train_sae_ls.append(acc_sae)
		# Evaluate the model on the test set
		test_sae = evaluate_model(model, stest_loader)
		acc_test_sae_ls.append(test_sae)

	
	print('----------------MLP for DAE representations---------------')
	n_dim = 32 
	num_classes = 10

	acc_train_dae_ls = []
	acc_test_dae_ls = []
	for _ in range(10):
		model = MLPClassifier(input_dim=n_dim, num_classes=num_classes).to(device)
		criterion = nn.CrossEntropyLoss()
		optimizer = optim.Adam(model.parameters(), lr=0.001)
		# Train the model
		acc_dae = train_model(model, dtrain_loader, criterion, optimizer, num_epochs=nepochs)
		acc_train_dae_ls.append(acc_dae)
		# Evaluate the model on the test set
		test_dae = evaluate_model(model, dtest_loader)
		acc_test_dae_ls.append(test_dae)

	## plot the accuracy
	plt.figure(figsize=(4,4))
	plt.plot(np.mean(acc_train_sae_ls,axis=0), c='b',label='SAE')
	plt.fill_between(range(nepochs), np.mean(acc_train_sae_ls,axis=0)-np.std(acc_train_sae_ls,axis=0),\
		 np.mean(acc_train_sae_ls,axis=0)+np.std(acc_train_sae_ls,axis=0),color='b', alpha=0.3)
	plt.plot(np.mean(acc_train_dae_ls,axis=0),c='orange', label='DAE')
	plt.fill_between(range(nepochs), np.mean(acc_train_dae_ls,axis=0)-np.std(acc_train_dae_ls,axis=0),\
		 np.mean(acc_train_dae_ls,axis=0)+np.std(acc_train_dae_ls,axis=0),color='orange', alpha=0.3)
	plt.title('Train Accuracy')
	plt.xlabel('Epoch')
	plt.ylabel('Accuracy (%)')
	plt.legend()
	plt.savefig(plotpath + 'acc_decode_rep.png', bbox_inches='tight')
	plt.close()

	# box plot test accuracy
	plt.figure(figsize=(4,4))
	plt.boxplot([acc_test_sae_ls,acc_test_dae_ls], labels=['SAE','DAE'])
	plt.title('Test Accuracy')
	plt.ylabel('Accuracy (%)')
	plt.savefig(plotpath + 'test_acc_decode_rep.png', bbox_inches='tight')
	plt.close()

	stat, p = mannwhitneyu(acc_test_sae_ls, acc_test_dae_ls)
	print('Statistics=%.3f, p=%.3f' % (stat, p))

	np.save(plotpath + 'acc_train_sae.npy',acc_train_sae_ls)
	np.save(plotpath + 'acc_test_sae.npy',acc_test_sae_ls)
	np.save(plotpath + 'acc_train_dae.npy',acc_train_dae_ls)
	np.save(plotpath + 'acc_test_dae.npy',acc_test_dae_ls)




	# Train SVM on the representations
	# print('----------------SVM for SAE representations---------------')
	# svm_model = train_svm(strain_loader)
	# # Evaluate SVM model
	# evaluate_svm(svm_model, stest_loader)

	# print('----------------SVM for DAE representations---------------')
	# svm_model = train_svm(dtrain_loader)
	# # Evaluate SVM model
	# evaluate_svm(svm_model, dtest_loader)



