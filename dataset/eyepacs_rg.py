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

class EYEPACS_224_dataset(base_dataset):
    pass

class EYEPACS_aug_224_dataset(base_dataset_aug):
    pass


def get_eyepacs_loaders(bs=128, df_path="no_path_provided"):
    
    df_train = pd.read_csv(df_path)
    df_train.aug_label = df_train.aug_label.astype(int)
    
    df_test = pd.read_csv("/projects/standard/jusun/shared/eyepacs/test.csv")
    


    ## split 20% of training for validation
    df_tmp = pd.read_csv("/projects/standard/jusun/shared/eyepacs/train.csv")
    _, idx_val = stratfy_sampling(df_tmp.label, ratio=0.2)
    df_val = df_tmp.iloc[idx_val].reset_index(drop=True)


    df_train.path = df_train.path.str.replace('/home/', '/projects/standard/')
    df_val.path = df_val.path.str.replace('/home/', '/projects/standard/')
    df_test.path = df_test.path.str.replace('/home/', '/projects/standard/')

    train_ds = EYEPACS_aug_224_dataset(df_train.path, df_train.label, df_train.aug_label, mode='train', transform_type="imagenet")
    val_ds = EYEPACS_224_dataset(df_val.path, df_val.label, mode='val', transform_type="imagenet")
    test_ds = EYEPACS_224_dataset(df_test.path, df_test.label, mode='val', transform_type="imagenet")
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=8, pin_memory=True)
    valloader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    testloader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    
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
    from tqdm import tqdm
    dss, stats = get_eyepacs_loaders()
    ys = []
    from tqdm import tqdm
    for x, y in tqdm(dss['train']):
        ys.extend(y.tolist())
        
    print(Counter(ys))