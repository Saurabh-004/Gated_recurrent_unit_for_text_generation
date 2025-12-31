from sympy import shape
import torch
from torch import nn


def get_params(input_dim, num_hiddens, output_dim, device):
    '''vocab_size: size of input and output space
        num_hiddens: hidden state dimension 
        device: CPU or GPU'''
    
    def normal(shape):
        '''Weights initialization with small random values'''
        return torch.randn(shape, device=device) * 0.01

    def three():
        return (
            normal((input_dim, num_hiddens)),      # W_x*
            normal((num_hiddens, num_hiddens)),    # W_h*
            torch.zeros(num_hiddens, device=device)
        )

    # GRU gates
    W_xz, W_hz, b_z = three()   # update gate
    W_xr, W_hr, b_r = three()   # reset gate
    W_xh, W_hh, b_h = three()   # candidate hidden

    # Output layer
    W_hq = normal((num_hiddens, output_dim))
    b_q = torch.zeros(output_dim, device=device)

    params = [
        W_xz, W_hz, b_z,
        W_xr, W_hr, b_r,
        W_xh, W_hh, b_h,
        W_hq, b_q
    ]

    for p in params:
        p.requires_grad_(True)

    return params



# defining a function that creates the initial memory of the GRU
# hidden state initialization function
def init_gru_state(batch_size, num_hiddens, device):
    '''retuns a tensor with a shape(batch_size, number of hidden units) with zero values'''
    return (torch.zeros((batch_size, num_hiddens), device=device), )

# Now defining the GRU model. 

def gru(inputs, state, params):
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q = params #unpacking parameters
    H, = state      #initial hidden state
    outputs = []
    for X in inputs: #Time-step loop
        Z = torch.sigmoid((X @ W_xz) + (H @ W_hz) + b_z)         #Update gate
        R = torch.sigmoid((X @ W_xr) + (H @ W_hr) + b_r)         #reset gate
        H_tilda = torch.tanh((X @ W_xh) + ((R * H) @ W_hh) + b_h) #candidate hidden state
        H = Z * H + (1 - Z) * H_tilda                             #hidden state
        Y = H @ W_hq + b_q                                       #output layer
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H,)         #(H,) final state
