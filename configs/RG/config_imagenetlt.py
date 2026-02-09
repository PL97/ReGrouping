import torch.nn as nn

import sys
sys.path.append("../")

from dataset import imagenetLT_rg

def config_training_opt(rg_threshold):
    df_path=f"/home/jusun/peng0347/ReGrouping/RG/imagenetlt/{rg_threshold}/imagenetlt_train.csv"
    bs = 256
    dls, stats = imagenetLT_rg.get_imagenetlt_rg_loaders(bs=bs, df_path=df_path)
    training_opt = {
        "bs": bs,
        "num_epochs": 300,
        "lr": 0.1,
        "num_classes": len(stats['label_map'].keys()),
        "num_classes_true": 1000,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats,
        "label_map": stats['label_map']
    }
    return training_opt