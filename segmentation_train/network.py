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


## blocks for convlstm block, encoder block, decoder block, output block 
class ConvLSTMCell(pl.LightningModule):

    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding= kernel_size[0]//2, kernel_size[0]//2
    

        self.convlstm = nn.Conv2d(in_channels= self.input_dim+self.hidden_dim,
                                  out_channels = 4*hidden_dim,
                                  kernel_size= self.kernel_size,
                                  padding= self.padding,
                                  
        )
        self.h0 = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))
        self.c0 = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))

    def forward(self,input_tensor,current_state):
        h_current, c_current   = current_state

        input_hidden_concat = torch.cat([input_tensor,h_current],dim=1)
        conv_input_hidden_concat = self.convlstm(input_hidden_concat)
        cc_i,cc_f,cc_o,cc_g  = torch.split(conv_input_hidden_concat,self.hidden_dim,dim=1)
        it=  torch.sigmoid(cc_i)
        ft = torch.sigmoid(cc_f)
        ot = torch.sigmoid(cc_o)
        gt = torch.tanh(cc_g)

        ct = (c_current*ft) +(it*gt)
        ht = torch.tanh(ct)*ot

        return ht, ct

    def hidden_states(self,batch_size,image_size):
        height,width= image_size
        device = next(self.parameters()).device  
        h = self.h0.expand(batch_size, -1, height, width).contiguous().to(device)
        c = self.c0.expand(batch_size, -1, height, width).contiguous().to(device)
        
        return h, c

class ConvLSTM_block(pl.LightningModule):

    def __init__(self,input_dim, hidden_dim,dropout, kernel_size=(3,3)):
        super(ConvLSTM_block, self).__init__()

        self.convlstm_layer = ConvLSTMCell(input_dim,hidden_dim,kernel_size)
     
        
        self.relu = nn.LeakyReLU(inplace=True)
        self.in_norm = nn.InstanceNorm2d(hidden_dim)
        
        self.conv = nn.Sequential(nn.Conv2d(hidden_dim,hidden_dim,kernel_size=3,padding=1),dropout,
                                  nn.InstanceNorm2d(hidden_dim),
                                  nn.LeakyReLU(inplace=True)
                                )
       
        

    
    def forward(self,input_Seq,warmup_steps=2):
        B,T,C,H,W = input_Seq.size()
        device = input_Seq.device

        h, c = self.convlstm_layer.hidden_states(batch_size=B,image_size=(H,W))
        h,c = h.to(device), c.to(device)

        output_seq=[]

        #first_frame = input_Seq[:,0]
        #for _ in range(warmup_steps):
        #    h,c = self.convlstm_layer(first_frame, (h, c))
        #   h_seq = self.relu(self.in_norm(h))
        #   _= self.conv(h_seq)


        for time in range(T):
            input_t = input_Seq[:, time]  # Shape: [B, C, H, W]    
            h, c = self.convlstm_layer(input_t, (h, c))
            h_seq = self.relu(self.in_norm(h))
            output_h = self.conv(h_seq)
            output_seq.append(output_h.unsqueeze(1)) # adding time dimension back [B,1,C,H,W]
            

        output_seq = torch.cat(output_seq,dim=1)  ##stacking the timepoints back 

        return output_seq


class downsample_block(pl.LightningModule):

    def __init__(self,in_channels,out_channels):
        super(downsample_block, self).__init__()

        
        self.pool = nn.MaxPool2d((2,2))
        

    
    def forward(self,encoder_input):
         
        B,T,C,H,W = encoder_input.size()
        enc_input= encoder_input.view(B*T,C,H,W)
     
        pool_output = self.pool(enc_input)
        pool_output = pool_output.view(B,T,C,pool_output.size(2),pool_output.size(3))
        return pool_output
        

class upsample_block(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.view(B*T, C, H, W)

        x = self.upsample(x)

        _, C2, H2, W2 = x.shape
        x = x.view(B, T, C2, H2, W2)
        return x

class decoder_block(pl.LightningModule):
    def __init__(self, in_channles,out_channels):
        super(decoder_block,self).__init__()
        self.out_channels = out_channels

        self.conv_block_1 = nn.Sequential(nn.Conv2d(in_channles,out_channels,kernel_size=3,padding=1),
                                    nn.InstanceNorm2d(out_channels),
                                    nn.LeakyReLU(inplace=True)
        )

        self.conv_block_2 = nn.Sequential(nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1),
                                    nn.InstanceNorm2d(out_channels),
                                    nn.LeakyReLU(inplace=True)

        )
    
    def forward(self,upconv_inputs):
        B,T,C,H,W = upconv_inputs.size()
        up_input= upconv_inputs.view(B*T,C,H,W)
     
        dec_conv = self.conv_block_1(up_input)
        dec_conv_out = self.conv_block_2(dec_conv)
        dec_conv_out = dec_conv_out.view(B,T,self.out_channels,H,W)
        return dec_conv_out


class encoder_block(pl.LightningModule):
    def __init__(self, in_channles,out_channels):
        super(encoder_block,self).__init__()
        self.out_channels = out_channels

        self.conv_block_1 = nn.Sequential(nn.Conv2d(in_channles,out_channels,kernel_size=3,padding=1),
                                    nn.InstanceNorm2d(out_channels),
                                    nn.LeakyReLU(inplace=True)
        )

        self.conv_block_2 = nn.Sequential(nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1),
                                    nn.InstanceNorm2d(out_channels),
                                    nn.LeakyReLU(inplace=True)

        )
    
    def forward(self,upconv_inputs):
        B,T,C,H,W = upconv_inputs.size()
        up_input= upconv_inputs.view(B*T,C,H,W)
     
        dec_conv = self.conv_block_1(up_input)
        dec_conv_out = self.conv_block_2(dec_conv)
        dec_conv_out = dec_conv_out.view(B,T,self.out_channels,H,W)
        return dec_conv_out



class output_block(pl.LightningModule):
    def __init__(self, in_channles,out_channels):
        super(output_block,self).__init__()
        self.out_channels = out_channels

        self.out_conv = nn.Sequential(nn.Conv2d(in_channles,out_channels,kernel_size=1),)
                                    
         #nn.Softmax(dim=1)

    
    def forward(self,final_decoder_input):
        B,T,C,H,W = final_decoder_input.size()
        final_input= final_decoder_input.view(B*T,C,H,W)
     
        out = self.out_conv(final_input)
        
        out = out.view(B,T,self.out_channels,H,W)
        return out
class ConvLSTM_block_res(pl.LightningModule):

    def __init__(self,input_dim, hidden_dim,dropout, kernel_size=(3,3)):
        super(ConvLSTM_block_res, self).__init__()

        self.convlstm_layer = ConvLSTMCell(input_dim,hidden_dim,kernel_size)
     
        
        self.relu = nn.LeakyReLU(inplace=True)
        self.in_norm = nn.InstanceNorm2d(hidden_dim)
        
        self.conv = nn.Sequential(nn.Conv2d(hidden_dim,hidden_dim,kernel_size=3,padding=1),dropout,
                                  nn.InstanceNorm2d(hidden_dim),
                                  
                                )

        self.res= nn.Conv2d(input_dim, hidden_dim, kernel_size=1) \
                     if input_dim != hidden_dim else nn.Identity()
       
        

    
    def forward(self,input_Seq,warmup_steps=2):
        B,T,C,H,W = input_Seq.size()
        device = input_Seq.device

        h, c = self.convlstm_layer.hidden_states(batch_size=B,image_size=(H,W))
        h,c = h.to(device), c.to(device)

        output_seq=[]

        #first_frame = input_Seq[:,0]
        #for _ in range(warmup_steps):
        #    h,c = self.convlstm_layer(first_frame, (h, c))
        #   h_seq = self.relu(self.in_norm(h))
        #   _= self.conv(h_seq)
        for time in range(T):
            input_t = input_Seq[:, time]  # Shape: [B, C, H, W]    
            h, c = self.convlstm_layer(input_t, (h, c))
            h_seq = self.relu(self.in_norm(h))
            output_h = self.conv(h_seq)
            output_h = self.relu(output_h+self.res(input_t))
            output_seq.append(output_h.unsqueeze(1)) # adding time dimension back [B,1,C,H,W]
            

        output_seq = torch.cat(output_seq,dim=1)  ##stacking the timepoints back 

        return output_seq

#### UnetLSTM (3 encoders LSTM, 1 bottleneck LSTM, 3 decoders double conv)
class Unet_lstm_main(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(Unet_lstm_main,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features

   

        self.encoder1 = ConvLSTM_block(input_dim=in_channels,hidden_dim=features,dropout=nn.Dropout2d(0.0))
        self.pool1 = downsample_block(features,features)

        self.encoder2 = ConvLSTM_block(features,features*2,dropout=nn.Dropout2d(0))
        self.pool2 = downsample_block(features*2,features*2)

        self.encoder3 = ConvLSTM_block(features*2,features*4,dropout=nn.Dropout2d(0.0))
        self.pool3 = downsample_block(features*4,features*4)

        
     
        self.bottleneck= ConvLSTM_block(features*4,features*8,nn.Dropout2d(0.0))
     
        self.up3 =upsample_block()
        self.decoder3 = decoder_block(features*12,features*4)
        
        self.up2 =upsample_block()
        self.decoder2 = decoder_block(features*6,features*2)
        
        self.up1 =upsample_block()
        self.decoder1 = decoder_block(features*3,features)

        self.out =output_block(features,out_channels)

    def forward(self,x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bn = self.bottleneck(self.pool3(enc3))

        dec3 = self.up3(bn)    
        dec3 = torch.cat([dec3,enc3],dim=2)
        dec3 = self.decoder3(dec3)

        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2,enc2],dim=2)
        dec2 = self.decoder2(dec2)
         
        dec1 = self.up1(dec2)
        dec1 = torch.cat([dec1,enc1],dim=2)
        dec1 = self.decoder1(dec1)

        output1 = self.out(dec1)
        return output1


#### UnetLSTM (3 Double conv Encoders + 1 LSTM block + 3 LSTM Decoders)
class Unet_lstm_decoder(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(Unet_lstm_decoder,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features

   

        self.encoder1 = encoder_block(in_channels,features)
        self.pool1 = downsample_block(features,features)

        self.encoder2 = encoder_block(features,features*2)
        self.pool2 = downsample_block(features*2,features*2)

        self.encoder3 = encoder_block(features*2,features*4)
        self.pool3 = downsample_block(features*4,features*4)

        
     
        self.bottleneck= ConvLSTM_block(features*4,features*8,nn.Dropout2d(0.0))
     
        self.up3 =upsample_block()
        self.decoder3 = ConvLSTM_block(features*12,features*4,nn.Dropout2d(0.0))
        
        self.up2 =upsample_block()
        self.decoder2 = ConvLSTM_block(features*6,features*2,nn.Dropout2d(0.0))
        
        self.up1 =upsample_block()
        self.decoder1 = ConvLSTM_block(features*3,features,nn.Dropout2d(0.0))

        self.out =output_block(features,out_channels)

    def forward(self,x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bn = self.bottleneck(self.pool3(enc3))

        dec3 = self.up3(bn)    
        dec3 = torch.cat([dec3,enc3],dim=2)
        dec3 = self.decoder3(dec3)

        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2,enc2],dim=2)
        dec2 = self.decoder2(dec2)
         
        dec1 = self.up1(dec2)
        dec1 = torch.cat([dec1,enc1],dim=2)
        dec1 = self.decoder1(dec1)

        output1 = self.out(dec1)
        return output1

####3 Double conv Encoders + 1 LSTM block + 3 double conv Decoders
class Unet_lstm_bn(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(Unet_lstm_bn,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features

   

        self.encoder1 = encoder_block(in_channels,features)
        self.pool1 = downsample_block(features,features)

        self.encoder2 = encoder_block(features,features*2)
        self.pool2 = downsample_block(features*2,features*2)

        self.encoder3 = encoder_block(features*2,features*4)
        self.pool3 = downsample_block(features*4,features*4)

        
     
        self.bottleneck= ConvLSTM_block(features*4,features*8,nn.Dropout2d(0.0))
     
        self.up3 =upsample_block()
        self.decoder3 = decoder_block(features*12,features*4)
        
        self.up2 =upsample_block()
        self.decoder2 = decoder_block(features*6,features*2)
        
        self.up1 =upsample_block()
        self.decoder1 = decoder_block(features*3,features)

        self.out =output_block(features,out_channels)

    def forward(self,x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bn = self.bottleneck(self.pool3(enc3))

        dec3 = self.up3(bn)    
        dec3 = torch.cat([dec3,enc3],dim=2)
        dec3 = self.decoder3(dec3)

        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2,enc2],dim=2)
        dec2 = self.decoder2(dec2)
         
        dec1 = self.up1(dec2)
        dec1 = torch.cat([dec1,enc1],dim=2)
        dec1 = self.decoder1(dec1)

        output1 = self.out(dec1)
        return output1

#####  3 LSTM Encoder + 1 LSTM block + 3 LSTM Decoders
class Unet_lstm_full(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(Unet_lstm_full,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features

   

        self.encoder1 = ConvLSTM_block(in_channels,features,nn.Dropout2d(0.0))
        self.pool1 = downsample_block(features,features)

        self.encoder2 = ConvLSTM_block(features,features*2,nn.Dropout2d(0.0))
        self.pool2 = downsample_block(features*2,features*2)

        self.encoder3 = ConvLSTM_block(features*2,features*4,nn.Dropout2d(0.0))
        self.pool3 = downsample_block(features*4,features*4)

        
     
        self.bottleneck= ConvLSTM_block(features*4,features*8,nn.Dropout2d(0.0))
     
        self.up3 =upsample_block()
        self.decoder3 = ConvLSTM_block(features*12,features*4,nn.Dropout2d(0.0))
        
        self.up2 =upsample_block()
        self.decoder2 = ConvLSTM_block(features*6,features*2,nn.Dropout2d(0.0))
        
        self.up1 =upsample_block()
        self.decoder1 = ConvLSTM_block(features*3,features,nn.Dropout2d(0.0))

        self.out =output_block(features,out_channels)

    def forward(self,x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bn = self.bottleneck(self.pool3(enc3))

        dec3 = self.up3(bn)    
        dec3 = torch.cat([dec3,enc3],dim=2)
        dec3 = self.decoder3(dec3)

        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2,enc2],dim=2)
        dec2 = self.decoder2(dec2)
         
        dec1 = self.up1(dec2)
        dec1 = torch.cat([dec1,enc1],dim=2)
        dec1 = self.decoder1(dec1)

        output1 = self.out(dec1)
        return output1


######## 2D Unet without lstm blocks #########

class Unet_2d(pl.LightningModule):
    def __init__(self,in_channels,out_channels,features):
        super(Unet_2d,self).__init__()
        self.in_channels= in_channels
        self.out_channels= out_channels
        self.features= features

   

        self.encoder1 = encoder_block(in_channels,features)
        self.pool1 = downsample_block(features,features)

        self.encoder2 = encoder_block(features,features*2)
        self.pool2 = downsample_block(features*2,features*2)

        self.encoder3 = encoder_block(features*2,features*4)
        self.pool3 = downsample_block(features*4,features*4)

        
     
        self.bottleneck= encoder_block(features*4,features*8)
     
        self.up3 =upsample_block()
        self.decoder3 = decoder_block(features*12,features*4)
        
        self.up2 =upsample_block()
        self.decoder2 = decoder_block(features*6,features*2)
        
        self.up1 =upsample_block()
        self.decoder1 = decoder_block(features*3,features)

        self.out =output_block(features,out_channels)

    def forward(self,x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bn = self.bottleneck(self.pool3(enc3))

        dec3 = self.up3(bn)    
        dec3 = torch.cat([dec3,enc3],dim=2)
        dec3 = self.decoder3(dec3)

        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2,enc2],dim=2)
        dec2 = self.decoder2(dec2)
         
        dec1 = self.up1(dec2)
        dec1 = torch.cat([dec1,enc1],dim=2)
        dec1 = self.decoder1(dec1)

        output1 = self.out(dec1)
        return output1


######Temporal attention in bottleneck #####################
'''class TemporalAttention1(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)

    def forward(self, x):
        B, T, C, H, W = x.shape

        x_pool = x.mean(dim=(-1, -2))  # [B, T, C]

        Q = self.q(x_pool)  # [B, T, C]
        K = self.k(x_pool)
        V = self.v(x_pool)

        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / (C ** 0.5),
            dim=-1
        )  # [B, T, T]

        out = torch.matmul(attn, V)  # [B, T, C]

        # better broadcasting (explicit + safe)
        out = out.unsqueeze(-1).unsqueeze(-1)

        return x + out
class TemporalAttention(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x):
        B, T, C, H, W = x.shape

        # process each frame to get Q, K, V maps
        x_flat = x.view(B*T, C, H, W)
        Q = self.q(x_flat).view(B, T, self.num_heads, self.head_dim, H, W)
        K = self.k(x_flat).view(B, T, self.num_heads, self.head_dim, H, W)
        V = self.v(x_flat).view(B, T, self.num_heads, self.head_dim, H, W)

        # for each spatial position, attend across T frames
        # reshape: [B, heads, H, W, T, head_dim]
        Q = Q.permute(0, 2, 4, 5, 1, 3)  # [B, heads, H, W, T, head_dim]
        K = K.permute(0, 2, 4, 5, 1, 3)
        V = V.permute(0, 2, 4, 5, 1, 3)

        # attention over T — each (h,w) attends to same (h,w) across frames
        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5),
            dim=-1
        )  # [B, heads, H, W, T, T]

        out = torch.matmul(attn, V)  # [B, heads, H, W, T, head_dim]

        # reassemble
        out = out.permute(0, 4, 1, 3, 5, 2)  # messy — use reshape carefully
        # cleaner:
        out = out.permute(0, 4, 1, 5, 2, 3).contiguous()
        out = out.view(B*T, C, H, W)
        out = self.proj(out)
        out = out.view(B, T, C, H, W)

        # residual + norm
        out = x + out
        out = self.norm(out.view(B*T, C, H, W)).view(B, T, C, H, W)
        return out    '''
