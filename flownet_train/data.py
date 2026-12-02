'''Dataset Preparation for optical flow, frame pair extraction'''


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


class UterusPairsDataset(Dataset):
    def __init__(self, data_filelist,transform=None):
        self.pairs = []  # (prev_frame, next_frame)
        self.mask_pairs = []
        self.transform = transform

        for file in data_filelist:
            volume_path =file["volumes"]
            #mask_path = file["masks"]
            
            volume_data = nib.load(volume_path).get_fdata()
            volume_data = np.squeeze(volume_data, axis=2)
            volume_tensor = torch.from_numpy(volume_data).float()
           
            sequence = volume_tensor.permute(2, 0, 1)  # t, h, w
            
           
            paired_frames = sequence.unfold(dimension=0, size=2, step=1)  # shape: [num_pairs,h, w,2] # unfold pairs
            #paired_frames = sequence.unfold(dimension=0, size=3, step=1)  # shape: [num_pairs,h, w,2] # unfold pairs
            
            paired_frames = paired_frames.permute(0,3,1,2)
            
            self.pairs.extend(paired_frames)               
            

    def __len__(self):
        
        return len(self.pairs)

    def __getitem__(self, idx):
        
        return self.pairs[idx]#,self.mask_pairs[idx]
    
class Uterus_3D(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size, num_workers):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def _prepare_data(self, data_phase):
        volume_list = sorted(
            glob(os.path.join(self.data_dir, f"{data_phase}_volumes", "*.nii.gz"))
        )
       

        return [
            {"volumes": vol}
            for vol in volume_list
        ]

    def setup(self, stage=None):

        if stage == "fit" or stage is None:
            train_datalist = self._prepare_data("train")
            val_datalist = self._prepare_data("validation")

            self.train_dataset = UterusPairsDataset(train_datalist)
            self.validation_dataset = UterusPairsDataset(val_datalist)


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.validation_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
