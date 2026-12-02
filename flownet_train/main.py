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
from data import Uterus_3D,UterusPairsDataset
from loss import photometric_smoothness_loss
from network import FlowNet_simple_SD



class TrainingModel(pl.LightningModule):
    def __init__(self,model):
        super(TrainingModel,self).__init__()
        self.model = model
       
        self.dl = photometric_smoothness_loss()
        self.train_loss = []
        self.val_loss = []
        
    def forward(self,x):
        return self.model(x)

    def training_step(self,train_batch, batch_idx):
        f = train_batch
        
        prev_frame= f[:,0:1,:,:]
        next_frame = f[:,1:2,:,:]
        #next_next_frame = f[:,2:3,:,:]

        
        #input_pair = torch.cat([prev_frame,next_frame,next_next_frame],1)
        input_pair = torch.cat([prev_frame,next_frame],1)
        
        predicted_flow = self.forward(input_pair)
        
        loss = self.dl(prev_frame,next_frame,predicted_flow)

       
        self.log('train_loss',loss,prog_bar=True)
        self.train_loss.append(loss)

        return loss
    
    def on_train_epoch_end(self):
        avg_dice_loss = torch.stack(self.train_loss).mean()
        self.logger.experiment.add_scalar("Train/Loss",avg_dice_loss,self.current_epoch)
        #last_lr = self.trainer.lr_scheduler[0]['scheduler'].get_last_lr()[0]
        #last_lr = self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0]
        #self.log('lr', prog_bar=True)
        #self.logger.experiment.add_scalar("Train/Learning_Rate",  self.current_epoch)
        
        self.train_loss.clear()

    def validation_step(self,val_batch, batch_idx):
        f = val_batch
        prev_frame= f[:,0:1,:,:]
        next_frame = f[:,1:2,:,:] 
        #prev_frame= val_batch[:,0,:,:]
        #next_frame = val_batch[:,1,:,:]
        #next_next_frame = f[:,2:3,:,:]

   

        
        #input_pair = torch.cat([prev_frame,next_frame,next_next_frame],1)
        input_pair = torch.cat([prev_frame,next_frame],1)
        predicted_flow = self.forward(input_pair)
       
       
        loss = self.dl(prev_frame,next_frame,predicted_flow)
        self.val_loss.append(loss)
        self.log('val_loss',loss,prog_bar=True)
        return loss
    
    def on_validation_epoch_end(self):
        avg_dice_loss = torch.stack(self.val_loss).mean()
        self.logger.experiment.add_scalar("Validation/Loss",avg_dice_loss,self.current_epoch)
        self.val_loss.clear()
        
        
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
 
        #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor=0.1,patience =5)
        #scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer,base_lr=1e-5,max_lr=1e-4,step_size_up=32,mode="triangular2") #32 #step size depends on no of iterations per epoch
       
        return {
             "optimizer":optimizer,

            
            #"lr_scheduler":{
            #   "scheduler":scheduler,
                
             
          #"monitor" : "val_loss",
          #  "interval": "epoch"
           # } 
        }          


## Main part : add data path, checkpoint folder
if __name__== "__main__":
    data= Uterus_3D("",batch_size=2,num_workers=2)  ## change here file path
    pl.seed_everything(42)

    

   
  

    logger = TensorBoardLogger("tb_logs",name="flow_net")
    checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',  
            filename=f'checkpoint_1',  # Filename for the checkpoint
            save_top_k=1,  # Save  best checkpoint
            mode='min',  #  (minimize val_loss)
            dirpath='')  # Directory to save checkpoints  
                                                                                                                                                                                                    
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=0.00, patience=15, verbose=False, mode="min")
    learning_rate_monitor = LearningRateMonitor(logging_interval="epoch",log_momentum=False)



    model =FlowNet_simple_SD(2,2,64)  #model
    
                                                    
    train_model = TrainingModel(model)
    trainer = pl.Trainer(max_epochs = 3000,
                        precision = "16-mixed",
                        accelerator="gpu" if torch.cuda.is_available() else "cpu", 
                        devices=1 if torch.cuda.is_available() else 0,
                                                                                                
                        callbacks=[checkpoint_callback,learning_rate_monitor,early_stop_callback],logger=logger) 
#trainer.fit(train_model, datamodule= data_module)                                                  
    trainer.fit(train_model,data)