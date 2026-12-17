# Define networks
import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import functional as F
import math
    

class CTRNN(nn.Module):
    """Continuous-time RNN.

    Parameters:
        input_size: Number of input neurons
        hidden_size: Number of hidden neurons
        dt: discretization time step in ms. 
            If None, dt equals time constant tau

    Inputs:
        input: tensor of shape (seq_len, batch, input_size)
        hidden: tensor of shape (batch, hidden_size), initial hidden activity
            if None, hidden is initialized through self.init_hidden()
        
    Outputs:
        output: tensor of shape (seq_len, batch, hidden_size)
        hidden: tensor of shape (batch, hidden_size), final hidden activity
    """

    def __init__(self, input_size, hidden_size, dt=None, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.tau = 100
        if dt is None:
            alpha = 1
        else:
            alpha = dt / self.tau
        self.alpha = alpha

        self.input2h = nn.Linear(input_size, hidden_size)
        self.h2h = nn.Linear(hidden_size, hidden_size)

    def init_hidden(self, input_shape):
        batch_size = input_shape[1]
        return torch.zeros(batch_size, self.hidden_size)

    def recurrence(self, input, hidden):
        """Run network for one time step.
        
        Inputs:
            input: tensor of shape (batch, input_size)
            hidden: tensor of shape (batch, hidden_size)
        
        Outputs:
            h_new: tensor of shape (batch, hidden_size),
                network activity at the next time step
        """
        h_new = torch.relu(self.input2h(input) + self.h2h(hidden))
        h_new = hidden * (1 - self.alpha) + h_new * self.alpha
        return h_new

    def forward(self, input, hidden=None):
        """Propogate input through the network."""
        
        # If hidden activity is not provided, initialize it
        if hidden is None:
            dtype = input.dtype
            hidden = self.init_hidden(input.shape).to(input.device).to(dtype)

        # Loop through time
        output = []
        steps = range(input.size(0))
        for i in steps:
            hidden = self.recurrence(input[i], hidden)
            output.append(hidden)

        # Stack together output from all time steps
        output = torch.stack(output, dim=0)  # (seq_len, batch, hidden_size)
        return output, hidden


class RNNNet(nn.Module):
    """Recurrent network model.

    Parameters:
        input_size: int, input size
        hidden_size: int, hidden size
        output_size: int, output size
    
    Inputs:
        x: tensor of shape (Seq Len, Batch, Input size)

    Outputs:
        out: tensor of shape (Seq Len, Batch, Output size)
        rnn_output: tensor of shape (Seq Len, Batch, Hidden size)
    """
    def __init__(self, input_size, n_layers, n_hidden_ls,rnn_size, output_size, **kwargs):
        super().__init__()

        # Store arguments
        self.input_size = input_size 
        self.hidden_size = rnn_size

        self.encoder = nn.Sequential()
        self.decoder = nn.Sequential()

        for i in range(n_layers):
            if i == 0:
                self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(input_size,n_hidden_ls[i]))
                # self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],n_hidden_ls[n_layers-i-2]))
            # elif i == n_layers-1:
            #     self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden_ls[i-1],n_hidden_ls[i]))
            #     # self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],input_size))
            else:
                self.encoder.add_module('encoder_{}'.format(i+1),nn.Linear(n_hidden_ls[i-1],n_hidden_ls[i]))
                # self.decoder.add_module('decoder_{}'.format(i+1),nn.Linear(n_hidden_ls[n_layers-i-1],n_hidden_ls[n_layers-i-2]))
        n_hidden_ls_reversed = n_hidden_ls[::-1]
        for j in range(n_layers):
            if j == 0:
                self.decoder.add_module('decoder_{}'.format(j+1),nn.Linear(n_hidden_ls_reversed[j],input_size))
            else:
                self.decoder.add_module('decoder_{}'.format(j+1),nn.Linear(n_hidden_ls_reversed[j],n_hidden_ls_reversed[j-1]))

        # Continuous time RNN
        self.rnn = CTRNN(n_hidden_ls[-1], rnn_size, **kwargs)

        # Output layer
        self.out = nn.Linear(rnn_size, n_hidden_ls[-1])
        


    def forward(self, x):
        # Encode
        x = self.encoder(x)
        # RNN
        rnn_output, _ = self.rnn(x)
        y = self.out(rnn_output)
        # Decode
        out = self.decoder(y)
        return  rnn_output,out 


    def get_input_size(self):
        return self.input_size