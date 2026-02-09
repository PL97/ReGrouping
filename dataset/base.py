
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from torchvision import transforms
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler
import pandas as pd
from collections import Counter
from PIL import Image
import torch.nn.functional as F

from albumentations import (Normalize, Resize, RandomResizedCrop, RandomCrop)
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import math


mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

NIHLT_transforms = {
    'train': transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        # transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) )
    ]),
    'val': transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) )
    ]),
    'test': transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) )
    ])
}


IN_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]),
    'test': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
}


inat_mean = (0.466, 0.471, 0.380)
inat_std = (0.195, 0.194, 0.192)

iNat18_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(inat_mean, inat_std)
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(inat_mean, inat_std)
    ]),
    'test': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(inat_mean, inat_std)
    ])
}



DF_transform = {
    "train": A.Compose([
        Resize(224, 224, always_apply=True),
        # RandomCrop(width=224, height=224),
        Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]),
    "val": A.Compose([
        Resize(224, 224),
        Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
}


def stratfy_sampling(labelList, ratio, return_mask=False):
    class_dict = {k:np.where(labelList==k)[0] for k in set(labelList)}
    test_idx = []
    for v in class_dict.values():
        np.random.shuffle(v)
        test_num = int(len(v) * ratio)
        test_idx.extend(v[:test_num])
    if return_mask:
        test_mask = np.zeros(len(labelList)).astype(int)
        test_mask[test_idx] = 1
        return 1-test_mask, test_mask
    else:
        return list(set(range(len(labelList)))- set(test_idx)), test_idx



class base_dataset(Dataset):
    def __init__(self, pathList: list, labelList: list, mode: str, transform_type: str="default") -> None:
        """init function

        Args:
            pathList (list): list of path to the images
            labelList (list): list of labels
            mode (str): dataset type 'train' or 'val'
        """
        super(base_dataset, self).__init__()
        assert mode in {"train", "val", "test"}
        
        self.pathList = pathList
        self.labelList = labelList
        self.mode = mode
    
        
        self.transform_type = transform_type
        if transform_type == "imagenet":
            self.transform = IN_transforms
        elif transform_type == "inat18":
            self.transform = iNat18_transforms            
        else:
            self.transform = DF_transform
        

    
    def __len__(self):
        return len(self.labelList)
    
    def __getitem__(self, idx):
        img = Image.open(self.pathList[idx]).convert("RGB")
        if self.transform_type == "imagenet" or self.transform_type == "inat18":
            img = self.transform[self.mode](img)
            return img, self.labelList[idx]
        else:
            img = self.transform[self.mode](image=np.array(img))
            return img['image'], self.labelList[idx]
        
        

class base_dataset_aug(Dataset):
    def __init__(self, pathList: list, labelList: list, aug_labelList: list, mode: str, transform_type: str="default") -> None:
        """init function

        Args:
            pathList (list): list of path to the images
            labelList (list): list of labels
            mode (str): dataset type 'train' or 'val'
        """
        super(base_dataset_aug, self).__init__()
        assert mode in {"train", "val", "test"}
        
        self.pathList = pathList
        self.labelList = labelList
        self.aug_labelList = aug_labelList
        self.mode = mode
    
        
        self.transform_type = transform_type
        if transform_type == "imagenet":
            self.transform = IN_transforms
        elif transform_type == "inat18":
            self.transform = iNat18_transforms
        else:
            self.transform = DF_transform
        

    
    def __len__(self):
        return len(self.labelList)
    
    def __getitem__(self, idx):
        img = Image.open(self.pathList[idx]).convert("RGB")
        if self.transform_type == "imagenet" or self.transform_type == "inat18":
            img = self.transform[self.mode](img)
            return img, self.labelList[idx], self.aug_labelList[idx]
        else:
            img = self.transform[self.mode](image=np.array(img))
            return img['image'], self.labelList[idx], self.aug_labelList[idx]




class base_dataset_nih(base_dataset):
    def __getitem__(self, idx):
        img = cv2.imread(self.pathList[idx])
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        img = NIHLT_transforms[self.mode](img)
        return img, self.labelList[idx]

class base_dataset_nih_aug(base_dataset_aug):
    def __getitem__(self, idx):
        img = cv2.imread(self.pathList[idx])
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        img = NIHLT_transforms[self.mode](img)
        return img, self.labelList[idx], self.aug_labelList[idx]


def ROS(df, label):
    counter_dict = Counter(label)
    max_samples = max([counter_dict[l] for l in set(label)])
    new_dfs = [df]
    for l in set(label):
        diff = max_samples - counter_dict[l]
        ## randomly choose samples
        tmp_idx = list(np.where(label==l)[0])
        repeat = math.ceil(diff/len(tmp_idx))
        tmp_idx *= repeat
        np.random.shuffle(tmp_idx)
        tmp_idx = tmp_idx[:diff]
        new_df = df.iloc[tmp_idx, :]
        new_dfs.append(new_df)
    return pd.concat(new_dfs).reset_index(drop=True)

def RUS(df, label):
    counter_dict = Counter(label)
    min_samples = min([counter_dict[l] for l in set(label)])
    new_dfs = [df]
    for l in set(label):
        ## randomly choose samples
        tmp_idx = list(np.where(label==l)[0])
        np.random.shuffle(tmp_idx)
        tmp_idx = tmp_idx[:min_samples]
        new_df = df.iloc[tmp_idx, :]
        new_dfs.append(new_df)
    return pd.concat(new_dfs).reset_index(drop=True)