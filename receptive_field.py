import numpy as np
import matplotlib.pyplot as plt
import torch

def get_RF_linear(model, data,input_shape):
	valid_set[0][0].size()
	receptive_field = torch.zeros((256, 12288), device=DEVICE)
	for i in trange(len(valid_set)):

		receptive_field += torch.ger(model.encode(valid_set[i][0].unsqueeze(0))[0].to(DEVICE), valid_set[i][0].view(-1).to(DEVICE)).to(DEVICE)
	receptive_field /= len(valid_set)
	return receptive_field