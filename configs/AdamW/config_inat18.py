import torch.nn as nn

import sys
sys.path.append("../")

from dataset import inat18

def config_training_opt():
    bs = 256
    dls, stats = inat18.get_inat18_loaders(bs=bs)
    training_opt = {
        "criterion": nn.CrossEntropyLoss(),
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.001,
        "num_classes": 8142,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats
    }
    return training_opt