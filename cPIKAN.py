import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import math
from typing import *




# Chebyshev polynomials based KAN layer
class ChebyKANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, degree):
        super(ChebyKANLayer, self).__init__()
        self.inputdim = input_dim
        self.outdim = output_dim
        self.degree = degree

        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))
        self.register_buffer("arange", torch.arange(0, degree + 1, 1))

    def forward(self, x):
        x = torch.tanh(x)
        x = x.view((-1, self.inputdim, 1)).expand(
            -1, -1, self.degree + 1
        )  
        x = x.acos()
        x *= self.arange
        x = x.cos()
        y = torch.einsum(
            "bid,iod->bo", x, self.cheby_coeffs
        )  
        y = y.view(-1, self.outdim)
        return y

class ChebyKAN(nn.Module):
    def __init__(self):
        super(ChebyKAN, self).__init__()
        self.chebykan1 = ChebyKANLayer(2, 8, 7)  
        self.ln1 = nn.LayerNorm(8)  
        self.chebykan2 = ChebyKANLayer(8, 8, 7)
        self.ln2 = nn.LayerNorm(8)
        self.chebykan3 = ChebyKANLayer(8, 1, 7) 
        
        

    def forward(self, x):
        x = self.chebykan1(x)
        x = self.ln1(x)
        x = self.chebykan2(x)
        x = self.ln2(x)
        x = self.chebykan3(x)
        return x

model = ChebyKAN()

D = 0.1    # Diffusion term
k = 0.5    # Reaction term
v = 1.0    # Convection term
L = 1.0    # Lengh
T = 1.0    # Time

# Initial condition
def u0(x):
    return torch.sin(math.pi * x)

# Boundary condition
def boundary_condition(x, t):
    return torch.zeros_like(x)

def generate_data(num_ic=100, num_bc=100, num_pde=2000):
    x_ic = torch.rand(num_ic, 1) * L
    t_ic = torch.zeros(num_ic, 1)
    u_ic = u0(x_ic)
    
    t_bc = torch.rand(num_bc, 1) * T
    x_bc0 = torch.zeros(num_bc//2, 1)
    x_bcL = L * torch.ones(num_bc//2, 1)
    x_bc = torch.cat([x_bc0, x_bcL], dim=0)
    u_bc = boundary_condition(x_bc, t_bc)
    
    x_pde = torch.rand(num_pde, 1) * L
    t_pde = torch.rand(num_pde, 1) * T
    
    return (
        torch.cat([x_ic, t_ic], dim=1), u_ic,
        torch.cat([x_bc, t_bc], dim=1), u_bc,
        torch.cat([x_pde, t_pde], dim=1)
    )


optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=50)#factor=0.5,0.8 ,patience=50,100,200


def train(model, optimizer, num_epochs=1001):
    losses = []
    loss_ic_list = []
    loss_bc_list = []
    loss_pde_list = []

    inputs_ic, u_ic, inputs_bc, u_bc, inputs_pde = generate_data()
    
    for epoch in range(num_epochs):

        optimizer.zero_grad()
        
        u_pred_ic = model(inputs_ic)
        loss_ic = F.mse_loss(u_pred_ic, u_ic)
        
        u_pred_bc = model(inputs_bc)
        loss_bc = F.mse_loss(u_pred_bc, u_bc)
        
        x_pde = inputs_pde[:, 0:1].requires_grad_(True)
        t_pde = inputs_pde[:, 1:2].requires_grad_(True)
        u_pde = model(torch.cat([x_pde, t_pde], dim=1))
        
        u_t = torch.autograd.grad(u_pde, t_pde, 
                                  grad_outputs=torch.ones_like(u_pde),
                                  create_graph=True)[0]
        u_t = torch.clamp(u_t, min=-1e3, max=1e3) 

        u_x = torch.autograd.grad(u_pde, x_pde,
                                  grad_outputs=torch.ones_like(u_pde),
                                  create_graph=True)[0]
        u_x = torch.clamp(u_x, min=-1e3, max=1e3)  

        u_xx = torch.autograd.grad(u_x, x_pde,
                                   grad_outputs=torch.ones_like(u_x),
                                   create_graph=True)[0]
        u_xx = torch.clamp(u_xx, min=-1e3, max=1e3)
        
        residual = u_t + v * u_x - D * u_xx + k * u_pde
        loss_pde = torch.mean(residual**2)

        total_loss = loss_ic + loss_bc + loss_pde
        
        reg_loss = sum(torch.norm(param, p=2) for param in model.parameters())
        total_loss += 1e-4 * reg_loss  
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  
        optimizer.step()

        scheduler.step(total_loss) 

        if math.isnan(total_loss.item()):  
            loss_ic = torch.tensor(1e6)  
            loss_bc = torch.tensor(1e6)  
            loss_pde = torch.tensor(1e6)  
        
        losses.append(total_loss.item())
        loss_ic_list.append(loss_ic.item())
        loss_bc_list.append(loss_bc.item())
        loss_pde_list.append(loss_pde.item())
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch} | Loss: {total_loss.item():.4e} | "
                  f"IC: {loss_ic.item():.2e} | BC: {loss_bc.item():.2e} | "
                  f"PDE: {loss_pde.item():.2e}")
    
    return losses, loss_ic_list, loss_bc_list, loss_pde_list

losses, loss_ic_list, loss_bc_list, loss_pde_list = train(model, optimizer)



def plot_losses(losses, loss_ic_list, loss_bc_list, loss_pde_list):
    epochs = range(len(loss_ic_list))
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, loss_ic_list, label='IC Loss', color=(186/255.0, 42/255.0, 47/255.0))
    plt.plot(epochs, loss_bc_list, label='BC Loss', color=(47/255.0, 83/255.0, 154/255.0))
    plt.plot(epochs, loss_pde_list, label='PDE Loss', color=(39/255.0,159/255.0,124/255.0))
    plt.yscale('log')  
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    ax = plt.gca() 
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    plt.legend()
    # plt.grid(True)
    plt.show()
    plt.savefig('training_loss_over_epochs_lr=5e-3_order=7_2881.tiff')
    plt.close()

plot_losses(losses,loss_ic_list, loss_bc_list, loss_pde_list)



