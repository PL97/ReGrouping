import torch.nn as nn

import sys
sys.path.append("../")

from dataset import ham_bin

def config_training_opt():
    bs = 256
    dls, stats = ham_bin.get_ham_bin_loaders(bs=bs)
    training_opt = {
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.001,
        "num_classes": 2,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats
    }
    return training_opt