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

class HAM_224_dataset(base_dataset):
    pass


lesion_to_num = {'nv': 0,
        'mel': 1,
        'bkl': 2,
        'bcc': 3,
        'akiec': 4,
        'vasc': 5,
        'df': 6}

def get_ham_loaders(bs=128, train_shuffle=True, resampling="none"):
    df = pd.read_csv("/home/jusun/shared/HAM/HAM10000.csv")
    df.dx = df.dx.map(lambda x: lesion_to_num[x])
    idx_train, idx_test = stratfy_sampling(df.dx, ratio=0.2)
    df_test = df.iloc[idx_test].reset_index(drop=True)
    df_tmp = df.iloc[idx_train].reset_index(drop=True)

    idx_train, idx_val = stratfy_sampling(df_tmp.dx, ratio=0.2)
    df_val = df_tmp.iloc[idx_val].reset_index(drop=True)
    df_train = df_tmp.iloc[idx_train].reset_index(drop=True)
    print(df.shape, df_train.shape, df_test.shape, df_val.shape)
    
    if resampling == "rus":
        df_train = RUS(df_train, df_train.dx)
    elif resampling == "ros":
        df_train = ROS(df_train, df_train.dx)
    else:
        pass


    train_ds = HAM_224_dataset(df_train.image_id, df_train.dx, mode='train')
    val_ds = HAM_224_dataset(df_val.image_id, df_val.dx, mode='val')
    test_ds = HAM_224_dataset(df_test.image_id, df_test.dx, mode='val')
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=train_shuffle, num_workers=8, pin_memory=True)
    valloader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    testloader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    
    dls = {'train': trainloader, 'val': valloader, 'test': testloader} 

    ## get dataset stats
    stats = {}
    for stage, tmp_df in zip(["full", "train", "val", "test"], [df, df_train, df_val, df_test]):
        stats.update({
            stage: {
                "size": tmp_df.shape[0],
                "label distribution": dict(Counter(tmp_df.dx).most_common())
            }
        })
    return dls, stats


if __name__ == "__main__":
    dss, stats = get_ham_loaders()
    
    from tqdm import tqdm
    for split in ['train', 'val', 'test']:
        ys = []
        for x, y in tqdm(dss[split]):
            ys.extend(y.tolist())
            
        print(Counter(ys))
    pass