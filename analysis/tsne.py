import numpy as np
from sklearn.manifold import TSNE
import sys

sys.path.append("../")
sys.path.append("./")

import argparse
import torch
import torch.nn as nn
import os
from lightning.pytorch import Trainer, seed_everything
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from sklearn.metrics import average_precision_score
import torchvision
from sklearn.decomposition import PCA
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from models import pl_warpper, models
from dataset import eyepacs, imagenetLT, inat18, eyepacs_bin, ham, ham_bin
from configs.RG.config_imagenetlt import config_training_opt as imagenetlt_rg_config
from configs.RG.config_inat18 import config_training_opt as inat18_rg_config
from configs.RG.config_ham import config_training_opt as ham_rg_config
from configs.RG.config_nihlt import config_training_opt as nihlt_rg_config
from configs.RG.config_eyepacs import config_training_opt as eyepacs_rg_config

from configs.SGD.config_imagenetlt import config_training_opt as imagenetlt_config
from configs.SGD.config_eyepacs import config_training_opt as eyepacs_config
from configs.SGD.config_inat18 import config_training_opt as inat18_config
from configs.SGD.config_nihlt import config_training_opt as nihlt_config
from configs.SGD.config_ham import config_training_opt as ham_config
from configs.SGD.config_ham_bin import config_training_opt as ham_bin_config
from configs.SGD.config_eyepacs_bin import config_training_opt as eyepacs_bin_config
from utils.baseline_loss import FocalLoss, LDAMLoss, LALoss, DP_loss
from lightning.pytorch import Trainer, seed_everything


def config(args):
    long_tail_split = [0, 1]
    if args.ds.lower() == "imagenetlt":
        long_tail_split = [20, 100]
        training_opt = imagenetlt_rg_config(args.rg_threshold) if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) else imagenetlt_config()
    elif args.ds.lower() == "ham":
        training_opt = ham_rg_config() if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) else ham_config()
    elif args.ds.lower() == "ham_bin":
        training_opt = ham_bin_config()
    elif args.ds.lower() == "nihlt":
        long_tail_split = [100, 1000]
        training_opt = nihlt_rg_config(args.rg_threshold) if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) else nihlt_config()
    elif args.ds.lower() == "inat18":
        long_tail_split = [20, 100]
        training_opt = inat18_rg_config() if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) else inat18_config()
    elif args.ds.lower() == "eyepacs":
        # training_opt = eyepacs_config()
        training_opt = eyepacs_rg_config() if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) else eyepacs_config()
    elif args.ds.lower() == "eyepacs_bin":
        training_opt = eyepacs_bin_config()
    else:
        exit(f"Dataset {args.ds.lower()} not found!")
        
    train_label_freq_map = training_opt['stats']['train']['label distribution']
    if "rg" in args.loss.lower() and "crt" not in args.loss.lower():
        class_freq = [train_label_freq_map[x] for x in range(training_opt['num_classes_true'])]
    else:
        class_freq = [train_label_freq_map[x] for x in range(training_opt["num_classes"])]    
        
    if args.loss.lower() == "ce" or ("rg" in args.loss.lower() and "crt" not in args.loss.lower()) or args.loss.lower() == "ros" or args.loss.lower() == "rus":
        training_opt["criterion"] = nn.CrossEntropyLoss()
    elif args.loss.lower() == "wce" or "crt" in args.loss.lower():
        weights = 1/torch.tensor(class_freq)
        weights /= torch.amin(weights)
        training_opt["criterion"] = nn.CrossEntropyLoss(weight=weights)
    elif args.loss.lower() == "focal":
        training_opt["criterion"] = FocalLoss(gamma=args.gamma)
    elif args.loss.lower() == "ldam":
        training_opt["criterion"] = LDAMLoss(class_freq, max_m=args.max_m, s=args.s)
    elif args.loss.lower() == "la":
        training_opt["criterion"] = LALoss(training_opt["dls"]['train'], tro=1, device=torch.device("cuda"))
    else:
        exit(f"criterion: {args.loss.lower()} not found!")
    
    if args.loss.lower() == "rg_dpl":
        # dp_matrix, C = create_dp_matrix(training_opt['label_map'])
        training_opt["criterion"] = DP_loss(matrix=torch.zeros(1, 1), C=0)
    
    

    dls = training_opt["dls"]
    num_classes = training_opt["num_classes"]
    input_shape = training_opt["input_shape"]



    try:
        net = torchvision.models.resnet50()
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()):
            model = pl_warpper.PL_rg_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net
        else:
            model = pl_warpper.PL_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net

    except:
        net = models.ResNet(num_layers=50, num_classes=num_classes, input_shape=input_shape, pretrained=False)
        if "mlp" in  args.loss.lower():
            in_features = net.fc_layers.in_features
            net.fc_layers = net.fc_layers = models.MLP(input_dim=in_features, hidden_dim=in_features, num_layers=3, output_dim=training_opt["num_classes"], bias=True)
        elif "crt" in args.loss.lower():
            net.fc_layers = nn.Linear(net.fc_layers.in_features, training_opt["num_classes"])
        
        if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()):
            model = pl_warpper.PL_rg_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net
        else:
            model = pl_warpper.PL_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net

    

        
        
    if ("rg" in args.loss.lower() and "crt" not in args.loss.lower()):
        model = pl_warpper.PL_rg_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net
    else:
        model = pl_warpper.PL_Warpper.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net

    return model, dls, class_freq, long_tail_split, training_opt


@torch.no_grad()
def my_tsne(dl, model, class_freq, long_tail_split, args):
    model.eval()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    features, targets = [], []
    model.fc = nn.Identity()
    
    for x, y in tqdm(dl):
        x, y = x.to(device), y.to(device)
        features.extend(model(x).cpu().numpy().tolist())
        targets.extend(y.cpu().numpy().tolist())
        
    targets, features = np.asarray(targets), np.asarray(features)

    # X_embedded = TSNE(n_components=2, learning_rate='auto',
    #               init='random', perplexity=3).fit_transform(features)
    
    # Reduce dimensions with PCA
    pca = PCA(n_components=20)
    pca_result = pca.fit_transform(features)

    # Apply t-SNE
    tsne = TSNE(n_components=2, verbose=1, perplexity=30, n_iter=1000)
    tsne_results = tsne.fit_transform(pca_result)

    # Add t-SNE results to DataFrame
    df = pd.DataFrame()
    df["y"] = targets
    df["comp-1"] = tsne_results[:, 0]
    df["comp-2"] = tsne_results[:, 1]

    sns.scatterplot(x="comp-1", y="comp-2", hue=df.y.tolist(),
                    palette=sns.color_palette("hls", 20),
                    data=df).set(title="data T-SNE projection") 
    plt.savefig(f"analysis/tsne/{args.ds}/{args.loss.lower()}.png")



def main():
    seed_everything(42, workers=True)

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()
    parser.add_argument('-ws', '--ws', type=str, default="workspace", help='Workspace')
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    parser.add_argument('-loss', '--loss', type=str, required=True, help='loss')
    parser.add_argument('-model', '--model', type=str, required=True, help='loss')
    parser.add_argument('-seed', '--seed', type=float, default=1, required=False, help='random seed')
    ## hyparameters
    parser.add_argument('-max_m', '--max_m', type=float, default=0.5, required=False, help='ldam max_m')
    parser.add_argument('-s', '--s', type=float, default=30, required=False, help='ldam s')
    parser.add_argument('-gamma', '--gamma', type=float, default=2, required=False, help='ldam focal gamma')
    parser.add_argument('-tro', '--tro', type=float, default=1, required=False, help='la tro')
    parser.add_argument('-tro_norm', '--tro_norm', action='store_true' , help='tro normalization')
    parser.add_argument('-tro_norm_p', '--tro_norm_p', type=float, default=1, help='tro normalization')
    parser.add_argument('-rg_threshold', '--rg_threshold', type=int, default=1000, required=False, help='rg treshold for spliting large classes')
    args = parser.parse_args()
    
    workspace = args.ws
    
    ckpt_path = f"./{workspace}/{args.ds.lower()}/{args.loss.lower()}/{args.seed}/checkpoints/best.ckpt"
    if not os.path.exists(ckpt_path):
        exit(f"cannot find the ckpt from path: {ckpt_path}")
    args.ckpt_path = ckpt_path
    
    model, dls, class_freq, long_tail_split, training_opt = config(args)
    
    if args.tro_norm:
        weight = model.fc_layers.weight.data
        tro_norm = torch.norm(weight, p=2, dim=1) ** args.tro_norm_p
        for i in range(weight.shape[0]):
            weight[i, :] /= tro_norm[i]
        model.fc_layers.weight.data = weight
    
    # model = pl_warpper.PL_Warpper.load_from_checkpoint(ckpt_path)
    # print(model)
    
    my_tsne(dls['btest'], model, class_freq, long_tail_split, args=args)
    
    

if __name__ == "__main__":
    # torch.set_float32_matmul_precision("high")
    main()



