import torch.nn as nn

import sys
sys.path.append("../")

from dataset import eyepacs_bin

def config_training_opt():
    bs = 256
    dls, stats = eyepacs_bin.get_eyepacs_bin_loaders(bs=bs)
    training_opt = {
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.1,
        "num_classes": len(stats['label_map'].keys()),
        "num_classes_true": 2,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats,
        "label_map": stats['label_map']
    }
    return training_opt