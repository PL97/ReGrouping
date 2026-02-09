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
sys.path.append("../dataset/")
from base import base_dataset, stratfy_sampling

class ImagenetLT_224_dataset(base_dataset):
    pass


def get_imagenetlt_loaders(bs=128, train_shuffle=True):
    # df_trainval = pd.read_csv("~/../shared/eyepacs/train.csv").sample(2000).reset_index(drop=True)
    # df_test = pd.read_csv("~/../shared/eyepacs/test.csv").sample(2000).reset_index(drop=True)
    # base_dir = "/scratch.global/peng0347/imagenet2014/"
    base_dir = "/scratch.global/peng0347/ImageNet2012/"
    
    
    df_train = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_train.txt", sep=" ", header=0, names=['path', 'label'])
    df_train.path = base_dir + df_train.path
    
    df_val = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_val.txt", sep=" ", header=0, names=['path', 'label'])
    df_val.path = base_dir + df_val.path
    df_test = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_test.txt", sep=" ", header=0, names=['path', 'label'])
    df_test.path = base_dir + df_test.path



    train_ds = ImagenetLT_224_dataset(df_train.path, df_train.label, mode='train', transform_type="imagenet")
    val_ds = ImagenetLT_224_dataset(df_val.path, df_val.label, mode='val', transform_type="imagenet")
    test_ds = ImagenetLT_224_dataset(df_test.path, df_test.label, mode='test', transform_type="imagenet")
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
    print("================= testing =====================")
    from tqdm import tqdm
    dss, stats = get_imagenetlt_loaders()
    ys = []
    from tqdm import tqdm
    for x, y in tqdm(dss['train']):
        ys.extend(y.tolist())
        
    print(Counter(ys))
