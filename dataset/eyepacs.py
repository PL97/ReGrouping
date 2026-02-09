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
sys.path.append("dataset/")
from base import base_dataset, stratfy_sampling, ROS, RUS

class EYEPACS_224_dataset(base_dataset):
    pass


def get_eyepacs_loaders(bs=128, train_shuffle=True, resampling="none"):
    df_trainval = pd.read_csv("/home/jusun/shared/eyepacs/train.csv")
    df_test = pd.read_csv("/home/jusun/shared/eyepacs/test.csv")


    ## split 20% of training for validation
    idx_train, idx_val = stratfy_sampling(df_trainval.label, ratio=0.2)
    df_val = df_trainval.iloc[idx_val].reset_index(drop=True)
    df_train = df_trainval.iloc[idx_train].reset_index(drop=True)
    
    if resampling == "rus":
        df_train = RUS(df_train, df_train.label)
    elif resampling == "ros":
        df_train = ROS(df_train, df_train.label)
    else:
        pass


    train_ds = EYEPACS_224_dataset(df_train.path, df_train.label, mode='train', transform_type="imagenet")
    val_ds = EYEPACS_224_dataset(df_val.path, df_val.label, mode='val', transform_type="imagenet")
    test_ds = EYEPACS_224_dataset(df_test.path, df_test.label, mode='val', transform_type="imagenet")
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=train_shuffle, num_workers=8, pin_memory=True)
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

if __name__ == "__main__":
    from tqdm import tqdm
    dss, stats = get_eyepacs_loaders()
    ys = []
    from tqdm import tqdm
    for x, y in tqdm(dss['train']):
        ys.extend(y.tolist())
        
    print(Counter(ys))