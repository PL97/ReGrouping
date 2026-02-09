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
from base import base_dataset, stratfy_sampling, base_dataset_aug

class ImagenetLT_224_dataset(base_dataset):
    pass

class ImagenetLT_aug_224_dataset(base_dataset_aug):
    pass


def get_imagenetlt_rg_loaders(bs=128, train_shuffle=True, RG=False, df_path="/home/jusun/peng0347/ReGrouping/RG/imagenetlt_train.csv"):
    # df_trainval = pd.read_csv("~/../shared/eyepacs/train.csv").sample(2000).reset_index(drop=True)
    # df_test = pd.read_csv("~/../shared/eyepacs/test.csv").sample(2000).reset_index(drop=True)
    base_dir = "/scratch.global/peng0347/ImageNet2012/"

    df_train = pd.read_csv(df_path)
    df_train.path = base_dir + df_train.path
    df_train.aug_label = df_train.aug_label.astype(int)

    df_val = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_val.txt", sep=" ", header=0, names=['path', 'label'])
    df_val.path = base_dir + df_val.path
    df_test = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_test.txt", sep=" ", header=0, names=['path', 'label'])
    df_test.path = base_dir + df_test.path


    train_ds = ImagenetLT_aug_224_dataset(df_train.path, df_train.label, df_train.aug_label, mode='train', transform_type="imagenet")
    val_ds = ImagenetLT_224_dataset(df_val.path, df_val.label, mode='val', transform_type="imagenet")
    test_ds = ImagenetLT_224_dataset(df_test.path, df_test.label, mode='test', transform_type="imagenet")
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=train_shuffle, num_workers=8, pin_memory=True)
    valloader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    testloader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=False)
    
    dls = {'train': trainloader, 'val': valloader, 'test': testloader} 

    ## get dataset stats
    stats = {}
    for stage, label in zip(["train", "train_aug", "val", "test"], [df_train.label, df_train.aug_label, df_val.label, df_test.label]):
        stats.update({
            stage: {
                "size": label.shape[0],
                "label distribution": dict(Counter(label).most_common())
            }
        })
    stats['label_map'] = dict(set(zip(df_train.aug_label, df_train.label)))
    return dls, stats


if __name__ == "__main__":
    print("================= testing =====================")
    from tqdm import tqdm
    dss, stats = get_imagenetlt_rg_loaders(RG=True)
    ys = []
    from tqdm import tqdm
    for x, y, y2 in tqdm(dss['train']):
        ys.extend(y2.tolist())
        
    print(Counter(ys))
