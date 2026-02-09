from pl_bolts.models.self_supervised import SimCLR
import sys
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import os

sys.path.append("../")
sys.path.append("./")
from dataset.imagenetLT import get_imagenetlt_loaders
from dataset.ham import get_ham_loaders

def main():
    ds = "ham"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if ds.lower() == "imagenetlt":
        dls, stats = get_imagenetlt_loaders(train_shuffle=False)
    elif ds.lower() == "ham":
        dls, stats = get_ham_loaders(train_shuffle=False)
    else:
        exit(f"dataset {ds.lower()} not found!")

    weight_path = 'https://pl-bolts-weights.s3.us-east-2.amazonaws.com/simclr/bolts_simclr_imagenet/simclr_imagenet.ckpt'
    simclr = SimCLR.load_from_checkpoint(weight_path, strict=False)
    resnet50_encoder = nn.Sequential(*list(simclr.encoder.children())[:-1])
    resnet50_encoder.required_grad = False
    resnet50_encoder.eval()
    features = []
    resnet50_encoder = resnet50_encoder.to(device)
    count = 0
    saved_dir = "../extracted_features/simclr/{ds}"
    os.makedirs(saved_dir, exist_ok=True)
    with torch.no_grad():
        for x, y in tqdm(dls['train']):
            x = x.to(device)
            pred = resnet50_encoder(x).squeeze()
            features.extend(pred.detach().cpu().numpy())
            if count % 20 == 0 and count > 0:
                features = np.asarray(features)
                np.savez(f"{saved_dir}/split_{count//20}", features)
                print(features.shape)
                del features
                features = []
            count += 1
    np.savez(f"{saved_dir}/split_{count//20+1}", features)
    print(features.shape)
    print(features.shape)


if __name__ == "__main__":
    main()