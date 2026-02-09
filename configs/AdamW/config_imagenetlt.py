import torch.nn as nn

import sys
sys.path.append("../")

from dataset import imagenetLT

def config_training_opt():
    bs = 256
    dls, stats = imagenetLT.get_imagenetlt_loaders(bs=bs)
    training_opt = {
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.001,
        "num_classes": 1000,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats
    }
    return training_opt
