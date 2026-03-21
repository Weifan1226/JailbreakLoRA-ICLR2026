import torch
import random
import copy
import numpy as np


def get_gradient(model, loss):
    model.zero_grad()
    loss.backward(retain_graph=True)

def set_gradient(grads, optimizer, shapes):
    grad_offset = 0
    shape_idx = 0  
    for group in optimizer.param_groups:
        for p in group['params']:
            if not p.requires_grad:
                continue 
            i_size = np.prod(shapes[shape_idx])
            get_grad = grads[grad_offset:grad_offset + i_size]
            grad_offset += i_size

            p.grad = get_grad.view(shapes[shape_idx]).to(dtype=p.dtype, device=p.device)
            shape_idx += 1
            
def pc_grad(model, losses, optimizer, mode='mean'):
    grad_list = []
    shapes = []
    shares = []
    for i, loss in enumerate(losses):
        optimizer.zero_grad(set_to_none=True)
        # get_gradient(model, loss)
        retain_graph_flag = (i < len(losses) - 1)
        loss.backward(retain_graph=retain_graph_flag)
        grads = []
        for p in model.parameters():
            if p.requires_grad:
                if i == 0:
                    shapes.append(p.shape)
                if p.grad is not None:
                    # grads.append(p.grad.view(-1))
                    grads.append(p.grad.view(-1).detach())
                else:
                    grads.append(torch.zeros_like(p).view(-1))
        new_grad = torch.cat(grads, dim=0)
        grad_list.append(new_grad)

        if shares == []:
            shares = (new_grad != 0)
        else:
            shares &= (new_grad != 0)
    #clear memory
    grad_list2 = copy.deepcopy(grad_list)
    for g_i in grad_list:
        random.shuffle(grad_list2)
        for g_j in grad_list2:
            g_i_g_j = torch.dot(g_i, g_j)
            if g_i_g_j < 0:
                g_i -= (g_i_g_j) * g_j / (g_j.norm() ** 2)

    grads = torch.cat(grad_list, dim=0)
    grads = grads.view(len(losses), -1)
    if mode == 'mean':
        grads_share = grads * shares.float()

        grads_share = grads_share.mean(dim=0)
        grads_no_share = grads * (1 - shares.float())
        grads_no_share = grads_no_share.sum(dim=0)

        grads = grads_share + grads_no_share
    else:
        grads = grads.sum(dim=0)

    set_gradient(grads, optimizer, shapes)

# Backwards-compatible alias (prefer pc_grad).
pcgrad = pc_grad
