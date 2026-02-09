import torch.nn as nn

import sys
sys.path.append("../")

from dataset import ham

def config_training_opt():
    bs = 256
    dls, stats = ham.get_ham_loaders(bs=bs)
    training_opt = {
        "bs": bs,
        "num_epochs": 100,
        "lr": 0.001,
        "num_classes": 7,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats
    }
    return training_opt
