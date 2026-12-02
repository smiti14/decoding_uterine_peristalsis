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


class Conv_block(nn.Module):
    def __init__(self, in_channles,out_channels,kernel_size,stride):
        super(Conv_block,self).__init__()

        self.conv_block_1 = nn.Sequential(nn.Conv2d(in_channles,out_channels,kernel_size,stride,padding=kernel_size//2),
                                    nn.BatchNorm2d(out_channels),
                                    nn.LeakyReLU(0.1,inplace=True)
        )#nn.InstanceNorm2d(out_channels)

       
    
    def forward(self,inputs):
        x_out= self.conv_block_1(inputs)
        return x_out


class Deconv_block(nn.Module):
    def __init__(self, in_channles,out_channels):
        super(Deconv_block,self).__init__()

        self.conv_block_1 = nn.Sequential(nn.ConvTranspose2d(in_channles,out_channels,kernel_size=4,stride =2, padding=1),
                                    
                                    nn.LeakyReLU(0.1,inplace=True)
        )

       
    
    def forward(self,inputs):
        x_out= self.conv_block_1(inputs)
        return x_out


class predict_flow(nn.Module):
    def __init__(self, in_channles):
        super(predict_flow,self).__init__()

        self.conv_block_1 = nn.Sequential(nn.Conv2d(in_channles,2,kernel_size=3, padding=1,stride=1,
                                ))

       
    
    def forward(self,inputs):
        x_out= self.conv_block_1(inputs)
        

        return x_out


class channel_attention_mod(nn.Module):
    def __init__(self,in_planes, ratio=16):
        super(channel_attention_mod,self).__init__()

        self.in_channels = in_planes


        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.shared_mlp = nn.Sequential(
          nn.Conv2d(in_planes,in_planes//ratio,kernel_size=1),
          nn.LeakyReLU(inplace=True),
          nn.Conv2d(in_planes//ratio,in_planes,kernel_size=1)
      )  ## given in the implementation to use rati0 =16

        self.sig = nn.Sigmoid()

    def forward(self,x):
        maxpool_out = self.shared_mlp(self.max_pool(x))
        avgpool_out = self.shared_mlp(self.avg_pool(x))

        pooling_out = maxpool_out + avgpool_out
        output = self.sig(pooling_out)


        return output




####### Simple FlowNetwork SD #####
class FlowNet_simple_SD(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(FlowNet_simple_SD,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features


        self.conv1 = Conv_block(in_channels,features,kernel_size=5,stride=1)
        self.conv2 = Conv_block(features,features,kernel_size=5,stride=1)

        self.conv3 = Conv_block(features,features*2,kernel_size=3,stride=2)
        self.conv3_1 = Conv_block(features*2,features*2,kernel_size=3,stride=1)

        self.conv4 = Conv_block(features*2,features*4,kernel_size=3,stride=2)
        self.conv4_1 = Conv_block(features*4,features*4,kernel_size=3,stride=1)

        
        
        self.deconv3 = Deconv_block(features*2+features*2,features)
        self.deconv2  = Deconv_block(features*2+features+2,features)

        
        self.predict_flow4  = predict_flow(features*4)
        self.predict_flow3 = predict_flow(features*2+features+2)
        self.predict_flow2 = predict_flow(features+features+2)
        
        self.upsampleflow4_to_3 = nn.ConvTranspose2d(in_channels=2,out_channels=2,kernel_size=4,stride=2,padding=1)
        self.upsampleflow3_to_2 = nn.ConvTranspose2d(in_channels=2,out_channels=2,kernel_size=4,stride=2,padding=1)
        
        self.init_weights()

    
    def crop_like(self,input, target):
        if input.size()[2:] == target.size()[2:]:
            return input
        else:
                return input[:, :, : target.size(2), : target.size(3)]
        
        
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0) 

    
    def forward(self,x):
        outconv2 = self.conv2(self.conv1(x))
        outconv3 = self.conv3_1(self.conv3(outconv2))
        outconv4 = self.conv4_1(self.conv4(outconv3))
        
        flow4 = self.predict_flow4(outconv4)
        flow4_up = self.crop_like(self.upsampleflow4_to_3(flow4),outconv3)
        outdeconv3 = self.crop_like(self.deconv3(outconv4),outconv3)
        concat3 = torch.cat([outconv3,outdeconv3,flow4_up],1)
        
        
        flow3 = self.predict_flow3(concat3)
        flow3_up = self.crop_like(self.upsampleflow3_to_2(flow3),outconv2)
        outdeconv2 = self.crop_like(self.deconv2(concat3),outconv2)
        concat2 = torch.cat([outconv2,outdeconv2,flow3_up],1)

        flow2 = self.predict_flow2(concat2)
        

        
        #return [flow2,flow3,flow4]
        return [flow2]