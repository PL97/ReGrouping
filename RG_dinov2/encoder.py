# from pl_bolts.models.self_supervised import SimCLR
# from SimCLR.trainer import SimCLR
import sys
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import os
import argparse
from lightning.pytorch import Trainer, seed_everything

sys.path.append("../")
sys.path.append("./")
from dataset.imagenetLT import get_imagenetlt_loaders
from dataset.ham import get_ham_loaders
from dataset.inat18 import get_inat18_loaders
from dataset.nihLT import get_nihlt_loaders
from dataset.eyepacs import get_eyepacs_loaders

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    args = parser.parse_args()
    ds = args.ds
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if ds.lower() == "imagenetlt":
        dls, stats = get_imagenetlt_loaders(train_shuffle=False)
    elif ds.lower() == "ham":
        dls, stats = get_ham_loaders(train_shuffle=False)
    elif ds.lower() == "inat18":
        dls, stats = get_inat18_loaders(train_shuffle=False)
    elif ds.lower() == "nihlt":
        dls, stats = get_nihlt_loaders(train_shuffle=False)
    elif ds.lower() == "eyepacs":
        dls, stats = get_eyepacs_loaders(train_shuffle=False)
    else:
        exit(f"dataset {ds.lower()} not found!")

    # weight_path = f"/home/jusun/peng0347/ReGrouping/pretrained_models/{ds.lower()}/simclr_ddp/checkpoints/best.ckpt"
    # simclr = SimCLR.load_from_checkpoint(weight_path, strict=False).convnet
    model = "dinov2_vits14_reg"
    dinov2_vitl14_reg_lc = torch.hub.load('facebookresearch/dinov2', model)
    dinov2_vitl14_reg_lc.linear_head = nn.Identity()
    
    dinov2_vitl14_reg_lc.required_grad = False
    dinov2_vitl14_reg_lc.eval()
    features = []
    dinov2_vitl14_reg_lc = dinov2_vitl14_reg_lc.to(device)
    count = 0
    saved_dir = f"../extracted_features/{model}/{ds.lower()}"
    os.makedirs(saved_dir, exist_ok=True)
    with torch.no_grad():
        for x, y in tqdm(dls['train']):
            x = x.to(device)
            pred = dinov2_vitl14_reg_lc(x).squeeze()
            features.extend(pred.detach().cpu().numpy())
            if count % 20 == 0 and count > 0:
                features = np.asarray(features)
                np.savez(f"{saved_dir}/split_{count//20}", features)
                print(features.shape)
                del features
                features = []
            count += 1
    np.savez(f"{saved_dir}/split_{count//20+1}", features)


if __name__ == "__main__":
    seed_everything(42, workers=True)
    main()