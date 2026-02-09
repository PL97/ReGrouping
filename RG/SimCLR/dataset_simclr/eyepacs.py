from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from torchvision import transforms
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler
import pandas as pd
from collections import Counter
from PIL import Image

from albumentations import (Normalize, Resize, RandomResizedCrop, RandomCrop)
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

import sys
sys.path.append("dataset_simclr/")
from base import base_dataset, stratfy_sampling

class EYEPACS_224_dataset(base_dataset):
    pass


def get_eyepacs_loaders(bs=128, train_shuffle=True):
    df_trainval = pd.read_csv("/home/jusun/shared/eyepacs/train.csv")
    df_test = pd.read_csv("/home/jusun/shared/eyepacs/test.csv")


    ## split 20% of training for validation
    idx_train, idx_val = stratfy_sampling(df_trainval.label, ratio=0.2)
    df_val = df_trainval.iloc[idx_val].reset_index(drop=True)
    df_train = df_trainval.iloc[idx_train].reset_index(drop=True)


    train_ds = EYEPACS_224_dataset(df_train.path,mode='train')
    val_ds = EYEPACS_224_dataset(df_val.path, mode='val')
    test_ds = EYEPACS_224_dataset(df_test.path, mode='val')
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, drop_last=True, shuffle=True, num_workers=8, pin_memory=True)
    valloader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    testloader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    
    dls = {'train': trainloader, 'val': valloader, 'test': testloader} 

    ## get dataset stats
    stats = {}
    for stage, tmp_df in zip(["train", "val", "test"], [df_train, df_val, df_test]):
        stats.update({
            stage: {
                "size": tmp_df.shape[0],
                "label distribution": dict(Counter(tmp_df.label).most_common())
            }
        })
    return dls, stats

def get_eyepacs_loaders_full(bs=128, train_shuffle=True):
    df_trainval = pd.read_csv("/home/jusun/shared/eyepacs/train.csv")
    df_test = pd.read_csv("/home/jusun/shared/eyepacs/test.csv")
    # Combine and reset index
    df_all = pd.concat([df_trainval, df_test]).reset_index(drop=True)



    train_ds = EYEPACS_224_dataset(df_all.path,mode='train')

    trainloader = DataLoader(train_ds, batch_size=bs, drop_last=True, shuffle=True, num_workers=8, pin_memory=True)
    
    dls = {'train': trainloader} 
    return dls


if __name__ == "__main__":
    from tqdm import tqdm
    dss, stats = get_eyepacs_loaders()
    ys = []
    from tqdm import tqdm
    for x, y in tqdm(dss['train']):
        ys.extend(y.tolist())
        
    print(Counter(ys))
