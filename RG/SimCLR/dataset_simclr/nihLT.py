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
import os

import sys
sys.path.append("dataset_simclr/")
from base import base_dataset, stratfy_sampling

CLASSES = [
            'No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Nodule',
            'Mass', 'Pneumothorax', 'Consolidation', 'Pleural_Thickening',
            'Cardiomegaly', 'Fibrosis', 'Edema', 'Tortuous Aorta', 'Emphysema',
            'Pneumonia', 'Calcification of the Aorta', 'Pneumoperitoneum', 'Hernia',
            'Subcutaneous Emphysema', 'Pneumomediastinum'
]


class NIHLT_224_dataset(base_dataset):
    pass


def get_nihlt_loaders(bs=128, train_shuffle=True):
    base_dir = "/scratch.global/trava029/nih_cxr/LongTailCXR/"
    
    df_train = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_train.csv")    
    train_path = df_train['id'].apply(lambda x: os.path.join("/scratch.global/trava029/nih_cxr/images/", x)).values.tolist()
    train_label = df_train[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values
    
    df_val = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_balanced-val.csv")    
    val_path = df_val['id'].apply(lambda x: os.path.join("/scratch.global/trava029/nih_cxr/images/", x)).values.tolist()
    val_label = df_val[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values
    
    
    df_test = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_test.csv")    
    test_path = df_test['id'].apply(lambda x: os.path.join("/scratch.global/trava029/nih_cxr/images/", x)).values.tolist()
    test_label = df_test[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values
    
    
    df_btest = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_balanced-test.csv")    
    btest_path = df_btest['id'].apply(lambda x: os.path.join("/scratch.global/trava029/nih_cxr/images/", x)).values.tolist()
    btest_label = df_btest[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values
    

    train_ds = NIHLT_224_dataset(train_path, mode='train')
    val_ds = NIHLT_224_dataset(val_path, mode='val')
    test_ds = NIHLT_224_dataset(test_path, mode='test')
    btest_ds = NIHLT_224_dataset(btest_path, mode='test')
    dss = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=train_shuffle, drop_last=True, num_workers=4, pin_memory=True)
    valloader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    testloader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    btestloader = DataLoader(btest_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    
    dls = {'train': trainloader, 'val': valloader, 'test': testloader, 'btest': btestloader} 

    ## get dataset stats
    stats = {}
    for stage, label in zip(["train", "val", "test"], [train_label, val_label, test_label]):
        stats.update({
            stage: {
                "size": label.shape[0],
                "label distribution": dict(Counter(label).most_common())
            }
        })
    return dls, stats


def get_nihlt_loaders_full(bs=128, train_shuffle=True):
    base_dir = "/scratch.global/peng0347/NIHLT/"
    img_dir = "/scratch.global/peng0347/NIHLT/images/"
    
    df_train = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_train.csv")    
    df_val = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_balanced-val.csv")  
    df_test = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_test.csv")
     
 
    # Combine and reset index
    df_all = pd.concat([df_train, df_val, df_test, df_test]).reset_index(drop=True)



    path = df_all['id'].apply(lambda x: os.path.join(img_dir, x)).values.tolist()
    label = df_all[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values 
    

    train_ds = NIHLT_224_dataset(path, mode='train')

    trainloader = DataLoader(train_ds, batch_size=bs, shuffle=train_shuffle, drop_last=True, num_workers=8, pin_memory=True)
    
    dls = {'train': trainloader} 

    return dls


if __name__ == "__main__":
    print("================= testing =====================")
    from tqdm import tqdm
    dss, stats = get_nihlt_loaders()
    ys = []
    from tqdm import tqdm
    for x, y in tqdm(dss['btest']):
        # ys.extend(y.tolist())
        pass
        
    # print(Counter(ys))
