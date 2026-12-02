from glob import glob
import os 
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader,Dataset,Subset
from torchvision import transforms
import SimpleITK as sitk
import nibabel  as nib
import numpy as np
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
import pytorch_lightning as pl
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping,LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.model_selection import KFold
from torch.autograd import Variable
import matplotlib.pyplot as plt
import torch.nn.init as init
from torch.nn.init import kaiming_normal_, constant_
from torchvision.utils import flow_to_image



def warp_imgs_flow(image, flow):
    
    B, C, H, W = image.size()
    device = flow.device

    # mesh grid
    xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
    xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
    yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
    grid = torch.cat((xx, yy), 1).float().to(device)
    vgrid = grid + flow

    # scale grid to [-1,1]
    vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :].clone() / max(W - 1, 1) - 1.0
    vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :].clone() / max(H - 1, 1) - 1.0

    vgrid = vgrid.permute(0, 2, 3, 1)

    output = F.grid_sample(image, vgrid,align_corners=True)
    return output

def charbonnier_loss(x,mask=None, alpha=0.45,epsilon=1e-6):
    loss= (torch.pow(x**2+epsilon**2,alpha))
    if mask is not None:
        loss = loss * mask
        return loss.sum() / (mask.sum() + 1e-6)  # normalization done here
    return loss.mean()

    #return loss

def l1_loss(x, mask=None):
    loss = torch.abs(x)
    if mask is not None:
        loss = loss * mask
        return loss.sum() / (mask.sum() + 1e-6)
    return loss.mean()


def smoothness_loss(flow,image):
    img_grad_y = torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :])
    img_grad_x = torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1])

    diff_y = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    diff_x = flow[:, :, :, 1:] - flow[:, :, :, :-1]

    weight_x = torch.exp(-50*img_grad_x)
    weight_y= torch.exp(-50*img_grad_y)

    smooth_loss =  charbonnier_loss(diff_y*weight_y) +  charbonnier_loss(diff_x*weight_x)
    #smooth_loss =  l1_loss(diff_y*weight_y) +  l1_loss(diff_x*weight_x)
    return smooth_loss

def photometric_loss_multiscale(prev_frame, next_frame,  flow):
    photometric_combo = 0.0
    
    #weighting = [1.0, 0.5,0.25]
    weighting = [1.0]
   
    
    for f, weights in zip(flow, weighting):
        
        h, w = f.shape[2], f.shape[3]

        
        prev_res = F.interpolate(prev_frame, size=(h, w), mode='bilinear', align_corners=True)
        next_res = F.interpolate(next_frame, size=(h, w), mode='bilinear', align_corners=True)
       
        warped_frame = warp_imgs_flow(next_res, f)   
        diff_frame = (warped_frame - prev_res)
        photometric_loss = charbonnier_loss(diff_frame)#,prev_res)
        #photometric_loss = l1_loss(diff_frame,prev_res)
        
        photometric_combo += weights * photometric_loss

    return photometric_combo







class photometric_smoothness_loss(nn.Module):
    def __init__(self, weight=0.01):
        super(photometric_smoothness_loss, self).__init__()
        self.weight = weight

    def forward(self, prev_frame, next_frame,flow_pyramid):
        photometric = photometric_loss_multiscale(prev_frame, next_frame,flow_pyramid)
        smooth_combo=  smoothness_loss(flow_pyramid[0],prev_frame)
        total_loss = photometric + self.weight* smooth_combo # (try: 0.05, 0.1 ,0.005)
        return total_loss 