from glob import glob
import os 
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader,Dataset,Subset, ConcatDataset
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
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2




class Gl_Dice_coef_loss(nn.Module):
    def __init__(self, num_classes=4):
        super(Gl_Dice_coef_loss, self).__init__()
        self.num_classes = num_classes

    def forward(self, y_pred, y_true):
        
        smooth = 1e-8
        B, T, C, H, W = y_pred.shape
       
        y_pred = F.softmax(y_pred, dim=2) 
        # One-hot encode ground truth: (B, T, H, W) - (B, T, H, W, C)
        #y_true = np.squeeze(y_true,axis=2)
        y_true = y_true.squeeze(2)
        y_true_onehot = F.one_hot(y_true.long(), num_classes=self.num_classes)  # (B, T, H, W, C).long()
        y_true_onehot = y_true_onehot.permute(0, 1, 4, 2, 3).float()  # (B, T, C, H, W)
        
        class_counts = torch.sum(y_true_onehot,dim=(0,1,3,4))  # sum over batch,depth,hieght, width
        w= 1.0/(class_counts+smooth)
        #w = 1.0 / (torch.sqrt(class_counts) + 1e-6)
        w=w/w.sum()
        w = w.view(1,1,self.num_classes)
        #print(w)

        intersection = (y_pred * y_true_onehot).sum(dim=(3,4))  # (B,T, C)
        union = y_pred.sum(dim=(3,4)) + y_true_onehot.sum(dim=(3,4))   # (B,T, C)

        dice = (2 * intersection + smooth) / (union + smooth)  # (B,T, C)
        
        dice_frame = dice.mean(dim=2) 
        mean_dice= dice_frame.mean() # over batches and time.. 
        return 1 - mean_dice
    




class FocalLoss(nn.Module):      
    def __init__(self, gamma=2, num_class=4):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.num_class = num_class

    def forward(self, y_pred, y_true):
        B, T, C, H, W = y_pred.shape

       
        with torch.no_grad():
            y_true_sq = y_true.squeeze(2)
            y_true_onehot = F.one_hot(y_true_sq.long(), num_classes=self.num_class)
            y_true_onehot = y_true_onehot.permute(0,1,4,2,3).float()
            class_counts = y_true_onehot.sum(dim=(0,1,3,4))
            w = 1.0 / (class_counts + 1e-8)
            #w = 1.0 / (torch.sqrt(class_counts) + 1e-6)
            w = w / w.sum()      
            #print(w)

        

        focal_loss_perframe = torch.zeros(B, T, device=y_true.device, dtype=y_pred.dtype)
        for t in range(T):
            ce_loss = F.cross_entropy(y_pred[:,t], y_true_sq[:,t].long(), reduction='none')
            pt = torch.exp(-ce_loss)
            w_perclass = w[y_true_sq[:,t]]
            focal_loss_perframe[:, t] = (w_perclass * (1 - pt)**self.gamma * ce_loss).mean(dim=(1,2)) 
            #focal_loss_perframe[:, t] = ((1 - pt)**self.gamma * ce_loss).mean(dim=(1,2)) 
        focal_loss=focal_loss_perframe.mean() 
        return focal_loss









class CombinedLoss(nn.Module):
    def __init__(self, weights=0.5, gamma=2, num_classes=4):
        super().__init__()
        self.weights = weights
        self.focal = FocalLoss( gamma=gamma,num_class=num_classes)
        self.dice = Gl_Dice_coef_loss(num_classes=num_classes)
     
        

    def forward(self, y_pred, y_true):
        dice_loss = self.dice(y_pred, y_true)
        focal_loss = self.focal(y_pred, y_true)
        total = dice_loss + focal_loss
        return total, dice_loss, focal_loss

