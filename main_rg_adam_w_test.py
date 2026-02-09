import os
from torch import optim, nn, utils
from torchvision.transforms import ToTensor
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning import loggers as pl_loggers
import torch
import argparse
import torchvision

from models import pl_warpper, models
from dataset import eyepacs, imagenetLT, inat18, eyepacs_bin, ham, ham_bin, nihLT
from configs.RG.config_nihlt import config_training_opt as nihlt_config
from configs.RG.config_eyepacs import config_training_opt as eyepacs_config
from configs.RG.config_ham import config_training_opt as ham_config
from utils.baseline_loss import FocalLoss, LDAMLoss, LALoss, DP_loss
from lightning.pytorch import Trainer, seed_everything
from collections import defaultdict


workspace = "workspace_adam_w_test"

def create_dp_matrix(label_map, p):
    print(label_map)
    C = len(label_map.keys())
    ret_m = torch.zeros(C, C)
    seen = defaultdict(lambda: [])
    for k, v in label_map.items():
        ret_m[k, k] = 1
        if v in seen:
            for kk in seen[v]:
                ret_m[kk, k] = p
                ret_m[k, kk] = p
        seen[v].append(k)
    
    ret_m /= torch.sum(ret_m, dim=1)
    return ret_m, C


def config(args, log=True):

    if args.ds.lower() == "nihlt":
        df_path=f"/home/jusun/peng0347/ReGrouping/RG/nihlt/simclr_w_test/{args.rg_threshold}/nihlt_train.csv"
        training_opt = nihlt_config(args.rg_threshold, df_path=df_path)
    elif args.ds.lower() == "ham":
        df_path=f"/home/jusun/peng0347/ReGrouping/RG/ham/simclr_w_test/{args.rg_threshold}/ham_train.csv"
        training_opt = ham_config(args.rg_threshold, df_path=df_path)
    elif args.ds.lower() == "eyepacs":
        df_path=f"/home/jusun/peng0347/ReGrouping/RG/eyepacs/simclr_w_test/{args.rg_threshold}/eyepacs_train.csv"
        training_opt = eyepacs_config(args.rg_threshold, df_path=df_path)
    else:
        exit("dataset not support, please use SGD opt")
        
    train_label_freq_map = training_opt['stats']['train_aug']['label distribution']
    class_freq = [train_label_freq_map[x] for x in range(training_opt["num_classes"])]
    if args.loss.lower() == "ce":
        training_opt["criterion"] = nn.CrossEntropyLoss()
    elif args.loss.lower() == "wce":
        weights = 1/torch.tensor(class_freq)
        weights /= torch.amin(weights)
        training_opt["criterion"] = nn.CrossEntropyLoss(weight=weights)
    elif args.loss.lower() == "focal":
        training_opt["criterion"] = FocalLoss(gamma=args.gamma)
    elif args.loss.lower() == "ldam":
        training_opt["criterion"] = LDAMLoss(class_freq, max_m=args.max_m, s=args.s)
    elif args.loss.lower() == "dpl":
        dp_matrix, C = create_dp_matrix(training_opt['label_map'], args.p)
        args.loss += str(args.p)
        training_opt["criterion"] = DP_loss(matrix=dp_matrix.cuda(), C=C)
    else:
        exit(f"criterion: {args.loss.lower()} not found!")

    dls = training_opt["dls"]
    stats = training_opt["stats"]
    num_classes = training_opt["num_classes"]
    num_classes_true = training_opt["num_classes_true"]
    bs = training_opt["bs"]
    num_epochs = training_opt["num_epochs"]
    input_shape = training_opt["input_shape"]

    # net = models.clipclf(num_classes=num_classes)
    # net = models.ResNet(num_layers=50, num_classes=num_classes, input_shape=input_shape, pretrained=args.tl)
    net = torchvision.models.resnet50(pretrained=args.tl)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    model = pl_warpper.PL_rg_Adam(net=net, num_classes=num_classes_true, training_opt=training_opt)

    tb_logger = pl_loggers.TensorBoardLogger(f'{workspace}/', name=args.ds.lower(), version=f"rg_{args.rg_threshold}_{args.loss.lower()}"+f"/{args.seed}/") if log else None

    checkpoint_callback = ModelCheckpoint(
        monitor='val_Acc@1',
        filename='best',
        save_top_k=1,
        mode='max',
        save_last=True
    )
    
    trainer = L.Trainer(accelerator="gpu",
                # precision=16,
                max_epochs=num_epochs,
                logger= tb_logger,
                callbacks=[checkpoint_callback])

    return model, dls, trainer




def main():

    seed_everything(42, workers=True)

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    parser.add_argument('-loss', '--loss', type=str, required=True, help='loss')
    parser.add_argument('-model', '--model', type=str, required=True, help='loss')
    ## hyparameters
    parser.add_argument('-p', '--p', type=float, default=0.5, required=False, help='dpl hyparam')
    parser.add_argument('-max_m', '--max_m', type=float, default=0.5, required=False, help='ldam max_m')
    parser.add_argument('-s', '--s', type=float, default=30, required=False, help='ldam s')
    parser.add_argument('-gamma', '--gamma', type=float, default=2, required=False, help='ldam focal gamma')
    parser.add_argument('-tro', '--tro', type=float, default=1, required=False, help='la tro')
    parser.add_argument('-seed', '--seed', type=float, default=1, required=False, help='random seed')
    parser.add_argument('-tl', '--tl', action='store_true', help='transfer learning from imagenet')
    parser.add_argument('-rg_threshold', '--rg_threshold', type=int, default=1000, required=False, help='rg treshold for spliting large classes')
    args = parser.parse_args()

    model, dls, trainer = config(args)
    seed_everything(args.seed, workers=True)
    
    if os.path.exists(f"./{workspace}/{args.ds.lower()}/rg_{args.rg_threshold}_{args.loss.lower()}/{args.seed}/checkpoints/last.ckpt"):
        checkpoint_path = f"./{workspace}/{args.ds.lower()}/rg_{args.rg_threshold}_{args.loss.lower()}/{args.seed}/checkpoints/last.ckpt"
    else:
        checkpoint_path = None
    
    
    trainer.fit(model=model, train_dataloaders=dls['train'], val_dataloaders=dls['val'], ckpt_path=checkpoint_path)

    trainer.test(model=model, ckpt_path=f"./{workspace}/{args.ds.lower()}/rg_{args.rg_threshold}_{args.loss.lower()}/{args.seed}/checkpoints/best.ckpt", dataloaders=dls['test'])


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
