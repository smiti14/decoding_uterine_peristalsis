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
from network import Unet_lstm_main, Unet_lstm_full, Unet_lstm_bn, Unet_lstm_decoder,Unet_2d,Unet_lstm_main_res#,Unet_lstm_main_temp_att
from data import Uterus_3D1
from loss import CombinedLoss
from torchinfo import summary
import torchvision.models as models


class TrainingModel(pl.LightningModule):
    def __init__(self,model):
        super(TrainingModel,self).__init__()
        self.model = model
       
        #self.dl = Gl_Dice_coef_loss()
        #self.dl = TverskyLoss()
        self.dl = CombinedLoss()
        #self.dl =  Gl_Dice_coef_loss_1()
        #self.dl = Focal_loss()
        self.train_loss = []
        self.val_loss = []
        

    def forward(self,x):
        return self.model(x)

    def training_step(self,train_batch, batch_idx):
        x,y_true= train_batch
       
        y_pred = self.forward(x)
       
       
        loss, dice_loss, focal_loss = self.dl(y_pred, y_true)


        #self.log('train_loss',loss,prog_bar=True,logger = True)
        self.log('train_loss',loss,prog_bar=True)
        self.log("train_dice_loss", dice_loss)
        self.log("train_focal_loss", focal_loss)
        #self.log("train_boundary_loss", boundary_loss)
        self.train_loss.append(loss)

        return loss
    
    def on_train_epoch_end(self):
        avg_dice_loss = torch.stack(self.train_loss).mean()
        self.logger.experiment.add_scalar("Train/Loss",avg_dice_loss,self.current_epoch)
        #last_lr = self.trainer.lr_scheduler[0]['scheduler'].get_last_lr()[0]
        #last_lr = self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0]
        #self.log('lr', last_lr, prog_bar=True)
        #self.logger.experiment.add_scalar("Train/Learning_Rate", last_lr, self.current_epoch)  
        self.train_loss.clear()

    def validation_step(self,val_batch, batch_idx):
        x,y_true= val_batch
      
        y_pred = self.forward(x)

        
        loss, dice_loss, focal_loss = self.dl(y_pred, y_true)

        #self.log('train_loss',loss,prog_bar=True,logger = True)
        self.log('val_loss',loss,prog_bar=True)
        self.log("val_dice_loss", dice_loss)
        self.log("val_focal_loss", focal_loss)
     

        self.val_loss.append(loss)
        #self.log('val_loss',loss,prog_bar = True, on_step= True, on_epoch = True)
        return loss
    
    def on_validation_epoch_end(self):
        avg_dice_loss = torch.stack(self.val_loss).mean()
        self.logger.experiment.add_scalar("Validation/Loss",avg_dice_loss,self.current_epoch)
        self.val_loss.clear()
        
        
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=5e-4)
 
        #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor=0.1,patience =5)
        #scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer,base_lr=5e-4,max_lr=5e-3,step_size_up=46,mode="triangular2") #32 #step size depends on no of iterations per epoch
        #scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
       
        return {
            "optimizer":optimizer,

            
            #"lr_scheduler":{
             #  "scheduler":scheduler,
                
             
         # "monitor" : "val_loss",
           # "interval": "epoch"
           # } 
        }          



### main script add file paths here for data, and checkpoints saving


if __name__== "__main__":
    data= Uterus_3D1("")  ## change here file path , add main data path
    pl.seed_everything(42)

    kf = KFold(n_splits=7, shuffle=True) # seven fold
    for fold,  (train_idx,val_idx) in enumerate(kf.split(data.dataset_list)):
        print(f"training started for Fold {fold+1} ")
    
        train_subset= Subset(data.dataset_list,train_idx)
        #print(train_subset)
        validation_subset = Subset(data.dataset_list,val_idx)
    
        train_transform = A.ReplayCompose([ToTensorV2()],additional_targets={'mask':'mask'}) 
        #train_aug_1 = A.ReplayCompose([A.MotionBlur(blur_limit=(3,7),angle_range=(0,90),direction_range=(-0.5, 0.5), p=1.0),ToTensorV2()],additional_targets={'mask':'mask'})A.CLAHE(clip_limit=3.0,p=0.3),
        train_aug_1 = A.ReplayCompose([A.CLAHE(clip_limit=3.0,p=1.0),     
                                        ToTensorV2()],additional_targets={'mask':'mask'})  
        #train_aug_2 = A.ReplayCompose([A.RandomGamma(p=1.0),
        #                               ToTensorV2()],additional_targets={'mask':'mask'})
        train_aug_3 = A.ReplayCompose([ A.Affine(scale=(1.5,1.5),p=1.0),
                                        ToTensorV2()],additional_targets={'mask':'mask'})
        train_aug_2 = A.ReplayCompose([A.RandomGamma(gamma_limit=(60, 180), p=1.0),ToTensorV2()],additional_targets={'mask':'mask'}) #110 before
        train_aug_4= A.ReplayCompose([A.MotionBlur(blur_limit=(5,7),angle_range=(180,180),direction_range=(-0.5, 0.5), p=1.0),ToTensorV2()],additional_targets={'mask':'mask'})
        train_aug_5 = A.ReplayCompose([    A.MedianBlur(blur_limit=(5,5),p=1.0),ToTensorV2()], additional_targets={'mask':'mask'})
        train_aug_6 = A.ReplayCompose([ A.GaussNoise(std_range=(0.01, 0.05), p=1.0), ToTensorV2() ], additional_targets={'mask':'mask'})


        val_transform = A.ReplayCompose([ToTensorV2()], additional_targets={'mask': 'mask'})  #A.CLAHE(clip_limit=2.0,p=0.1),

        
        
        #train_dataset = data.uterus_data_3d(train_subset, transform =train_aug_1)# transforms.Compose([transforms.ToTensor()]))
        train_1 = data.uterus_data_3d(train_subset, transform =train_transform)
        train_2 = data.uterus_data_3d(train_subset, transform =train_aug_1)
        train_3 = data.uterus_data_3d(train_subset, transform =train_aug_2)
        train_4 = data.uterus_data_3d(train_subset, transform =train_aug_3)
        train_5 = data.uterus_data_3d(train_subset, transform =train_aug_4)
        train_6 = data.uterus_data_3d(train_subset, transform =train_aug_5)
        train_7 = data.uterus_data_3d(train_subset, transform =train_aug_6)
        train_final = ConcatDataset([train_1, train_3, train_2,train_4,train_5,train_7,train_6]) 

        
        validation_dataset = data.uterus_data_3d(validation_subset, transform =val_transform)#transforms.Compose([transforms.ToTensor()])
    
    
        train_loader = DataLoader(train_final,batch_size =2, num_workers=2,shuffle=True)  #batchsize=2
        validation_loader = DataLoader(validation_dataset, batch_size=2 ,num_workers=2)
    
    
    
        logger = TensorBoardLogger("tb_logs",name="Unet_lstm")
        checkpoint_callback = ModelCheckpoint(
                 monitor='val_loss',  # Metric to monitor
                 filename=f'checkpoint_fold_{fold+1}',  # Filename for the checkpoint
                 save_top_k=1,  # Save  best checkpoint
                 mode='min',  #  (minimize val_loss)
                 dirpath='')  # Directory to save checkpoints .ckpt
                                                                                                                                                                                                     
        early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=0.00, patience=20, verbose=False, mode="min")
        learning_rate_monitor = LearningRateMonitor(logging_interval="epoch",log_momentum=False)


        
        model = Unet_lstm_main(1,4,32) ## model loading

    
        train_model = TrainingModel(model)
        trainer = pl.Trainer(max_epochs = 200,
                          precision = "16-mixed",
                          accelerator="gpu" if torch.cuda.is_available() else "cpu", 
                          devices=1 if torch.cuda.is_available() else 0,
                         
                          callbacks=[checkpoint_callback,learning_rate_monitor,early_stop_callback],logger=logger) 
    
        trainer.fit(train_model,train_loader,validation_loader)   