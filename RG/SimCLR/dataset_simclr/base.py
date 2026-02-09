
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
from torchvision import transforms


class ContrastiveTransformations:
    def __init__(self, base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transforms(x) for i in range(self.n_views)]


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
    def __init__(self, pathList: list, mode: str) -> None:
        """init function

        Args:
            pathList (list): list of path to the images
            labelList (list): list of labels
            mode (str): dataset type 'train' or 'val'
        """
        super(base_dataset, self).__init__()
        assert mode in {"train", "val", "test"}
        
        self.pathList = pathList
        self.mode = mode
    
        
        contrast_transforms = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomResizedCrop(size=224),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=21), # 0.1 x size (224)
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        self.transform = ContrastiveTransformations(contrast_transforms, n_views=2)
        

    
    def __len__(self):
        return len(self.pathList)
    
    def __getitem__(self, idx):
        img = Image.open(self.pathList[idx]).convert("RGB")
        return self.transform(img)