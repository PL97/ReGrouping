import torch.nn as nn

import sys
sys.path.append("../")

from dataset import eyepacs_rg

def config_training_opt(rg_threshold, df_path=None):
    if df_path == None:
        df_path=f"/projects/standard/jusun/peng0347/ReGrouping/RG/eyepacs/{rg_threshold}/eyepacs_train.csv"
    bs = 256
    dls, stats = eyepacs_rg.get_eyepacs_loaders(bs=bs, df_path=df_path)
    training_opt = {
        "bs": bs,
        "num_epochs": 200,
        "lr": 0.001,
        "num_classes": len(stats['label_map'].keys()),
        "num_classes_true": 5,
        "input_shape": (1, 3, 224, 224),
        "dls": dls,
        "stats": stats,
        "label_map": stats['label_map']
    }
    return training_opt