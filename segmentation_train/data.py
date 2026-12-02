'''Dataset Preparation for training
Takes input as HxWX1XT(time), arranges the data 
Converts volumes masks torch tensors
Applies albumentation augmentation to the time frames
'''



from glob import glob
import os 
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader,Dataset,Subset, ConcatDataset
from torchvision import transforms
import nibabel  as nib
import numpy as np
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping,LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import albumentations as A
from albumentations.pytorch import ToTensorV2


class Uterus_3D1(pl.LightningDataModule):
    def __init__(self,data_dir):
        super(Uterus_3D1,self).__init__()
        self.data_dir = data_dir
        self.dataset_list  = self._prepare_data()

    class uterus_data_3d(Dataset):
        def __init__(self,data_filelist,transform=None):
            self.data_filelist = data_filelist
            self.transform = transform
           

        def __len__(self):
            return (len(self.data_filelist))
        
        def __getitem__(self, index):

            volume_path = self.data_filelist[index]["volumes"]
            mask_path = self.data_filelist[index]["seg"]

            volume_data = nib.load(volume_path).get_fdata()
            mask_data = nib.load(mask_path).get_fdata()
            volume_data = np.squeeze(volume_data, axis=2)
            mask_data = np.squeeze(mask_data, axis=2)

            
            volume_data = torch.from_numpy(volume_data).float()
            volume_data = volume_data.permute(2,0,1)
            mask_data = torch.from_numpy(np.round(mask_data)).long()
            mask_data = mask_data.permute(2,0,1)
            
            if self.transform:
                frames = []
                masks = []

                # Apply transform once on first frame to get replay params
                first_frame = volume_data[0].numpy()
                first_mask = mask_data[0].numpy()

                first_transformed = self.transform(image=first_frame, mask=first_mask)
                replay = first_transformed['replay']

                frames.append(first_transformed["image"].unsqueeze(0))  # shape [1, H, W]
                masks.append(first_transformed["mask"].unsqueeze(0))

                # Replay same transform on all other frames
                for i in range(1, volume_data.shape[0]):
                    frame = volume_data[i].numpy()
                    mask = mask_data[i].numpy()

                    transformed = A.ReplayCompose.replay(replay, image=frame, mask=mask)
                    frames.append(transformed["image"].unsqueeze(0))
                    masks.append(transformed["mask"].unsqueeze(0))

                # Stack to [T, C=1, H, W]
                volume_data = torch.cat(frames)
                mask_data = torch.cat(masks)
            else:
                volume_data = volume_data.unsqueeze(1)  # add channel dim
                mask_data = mask_data.unsqueeze(1)
            if volume_data.ndim == 3:
                 volume_data = volume_data.unsqueeze(1)
            if mask_data.ndim == 3:
                 mask_data = mask_data.unsqueeze(1)

            return volume_data, mask_data
    
    def _prepare_data(self):
        volume_list = sorted(glob(os.path.join(self.data_dir,f"train_volumes","*.nii.gz")))
        masks_list = sorted(glob(os.path.join(self.data_dir,f"train_masks","*.nii.gz")))

        return [{"volumes":volume_name,"seg":mask_name} for volume_name, mask_name in zip(volume_list,masks_list)]