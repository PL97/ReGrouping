import torch.nn as nn

import sys
sys.path.append("../")

from dataset import eyepacs

def config_training_opt():
    bs = 256
    dls, stats = eyepacs.get_eyepacs_loaders(bs=bs)
    training_opt = {
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.001,
        "num_classes": 5,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats
    }
    return training_opt
