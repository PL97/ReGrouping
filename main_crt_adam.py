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
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning import loggers as pl_loggers
import torchvision

from models import pl_warpper, models
from dataset import eyepacs, imagenetLT, inat18, eyepacs_bin, ham, ham_bin
from configs.Adam.config_imagenetlt import config_training_opt as imagenetlt_config
from configs.Adam.config_eyepacs import config_training_opt as eyepacs_config
# from configs.Adam.config_inat18 import config_training_opt as inat18_config
from configs.Adam.config_nihlt import config_training_opt as nihlt_config
from configs.Adam.config_ham import config_training_opt as ham_config
# from configs.Adam.config_ham_bin import config_training_opt as ham_bin_config
# from configs.Adam.config_eyepacs_bin import config_training_opt as eyepacs_bin_config

from configs.RG.config_imagenetlt import config_training_opt as imagenetlt_rg_config
from configs.RG.config_eyepacs import config_training_opt as eyepacs_rg_config
from configs.RG.config_inat18 import config_training_opt as inat18_rg_config
from configs.RG.config_nihlt import config_training_opt as nihlt_rg_config
from configs.RG.config_ham import config_training_opt as ham_rg_config
from configs.RG.config_ham_bin import config_training_opt as ham_bin_rg_config
from configs.RG.config_eyepacs_bin import config_training_opt as eyepacs_bin_rg_config

from utils.baseline_loss import FocalLoss, LDAMLoss, LALoss
from lightning.pytorch import Trainer, seed_everything

# from main import config
workspace = "workspace_adam"

def config(args):

    if args.ds.lower() == "imagenetlt":
        training_opt = imagenetlt_config()
        if "rg" in args.loss.lower():
            tmp_opt = imagenetlt_rg_config(args.rg_threshold)
            training_opt['aug_num_classes'] = tmp_opt['num_classes']
    elif args.ds.lower() == "ham":
        training_opt = ham_config()
        if "rg" in args.loss.lower():
            tmp_opt = ham_rg_config(args.rg_threshold)
            training_opt['aug_num_classes'] = tmp_opt['num_classes']
    # elif args.ds.lower() == "ham_bin":
    #     training_opt = ham_bin_config()
    elif args.ds.lower() == "nihlt":
        training_opt = nihlt_config()
        if "rg" in args.loss.lower():
            tmp_opt = nihlt_rg_config(args.rg_threshold)
            training_opt['aug_num_classes'] = tmp_opt['num_classes']
    # elif args.ds.lower() == "inat18":
    #     training_opt = inat18_config()
    #     if args.loss.lower() == "rg":
    #         tmp_opt = inat18_rg_config()
    #         training_opt['aug_num_classes'] = tmp_opt['num_classes']
    elif args.ds.lower() == "eyepacs":
        training_opt = eyepacs_config()
        if "rg" in args.loss.lower():
            tmp_opt = eyepacs_rg_config(args.rg_threshold)
            training_opt['aug_num_classes'] = tmp_opt['num_classes']
    # elif args.ds.lower() == "eyepacs_bin":
    #     training_opt = eyepacs_bin_config()
    else:
        exit(f"Dataset {args.ds.lower()} not found!")
        
    dls = training_opt["dls"]
    stats = training_opt["stats"]
    num_classes = training_opt["num_classes"]
    bs = training_opt["bs"]
    num_epochs = training_opt["num_epochs"]
    input_shape = training_opt["input_shape"]
        
    train_label_freq_map = training_opt['stats']['train']['label distribution']
    class_freq = [train_label_freq_map[x] for x in range(training_opt["num_classes"])]
    
    training_opt["criterion"] = nn.CrossEntropyLoss()
    
    if "rg" in args.loss.lower():
        # net = models.ResNet(num_layers=50, num_classes=training_opt['aug_num_classes'], input_shape=input_shape, pretrained=False)
        net = torchvision.models.resnet50()
        net.fc = nn.Linear(net.fc.in_features, training_opt['aug_num_classes'])
    else:
        # net = models.ResNet(num_layers=50, num_classes=num_classes, input_shape=input_shape, pretrained=False)\
        net = torchvision.models.resnet50()
        net.fc = nn.Linear(net.fc.in_features, num_classes)

    
    net = pl_warpper.PL_Adam.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net
    
    
    in_features = net.fc.in_features
    if args.mlp:
        net.fc = models.MLP(input_dim=in_features, hidden_dim=in_features, num_layers=3, output_dim=training_opt["num_classes"], bias=True)
    else:
        net.fc = nn.Linear(in_features, training_opt["num_classes"])
    # torch.nn.init.xavier_uniform(net.fc.weight)

    for name, param in net.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False

    weights = 1/torch.tensor(class_freq)
    weights /= torch.amin(weights)
    training_opt["criterion"] = nn.CrossEntropyLoss(weight=weights)
    training_opt['lr'] = 0.1
    training_opt['num_epochs'] = args.epoch
    
    model = pl_warpper.PL_Warpper(net=net, num_classes=num_classes, training_opt=training_opt)
    
    if args.mlp:
        tb_logger = pl_loggers.TensorBoardLogger(f'{workspace}/', name=args.ds.lower(), version=f"crt_{args.loss.lower()}_mlp_epoch{args.epoch}"+f"/{args.seed}/")
    else:
        tb_logger = pl_loggers.TensorBoardLogger(f'{workspace}/', name=args.ds.lower(), version=f"crt_{args.loss.lower()}_epoch{args.epoch}"+f"/{args.seed}/")

    checkpoint_callback = ModelCheckpoint(
        monitor='val_Acc@1',
        filename='best',
        save_top_k=1,
        mode='max',
        save_last=True
    )
    
    trainer = L.Trainer(accelerator="gpu",
                # precision=16,
                max_epochs=training_opt['num_epochs'],
                logger= tb_logger,
                callbacks=[checkpoint_callback])
    return model, trainer, dls


def main():
    seed_everything(42, workers=True)

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    parser.add_argument('-loss', '--loss', type=str, required=True, help='loss')
    parser.add_argument('-model', '--model', type=str, required=True, help='loss')
    parser.add_argument('-mlp', '--mlp', action='store_true', help='loss')
    parser.add_argument('-seed', '--seed', type=float, default=1, required=False, help='random seed')
    parser.add_argument('-rg_threshold', '--rg_threshold', type=int, default=1000, required=False, help='rg treshold for spliting large classes')
    parser.add_argument('-epoch', '--epoch', type=int, default=50, required=False, help='finetune epoch')
    args = parser.parse_args()
    
    ## this is for loading pretrained model
    ckpt_path = f"./{workspace}/{args.ds.lower()}/{args.loss.lower()}/{args.seed}/checkpoints/best.ckpt"
    if not os.path.exists(ckpt_path):
        exit(f"cannot find the ckpt from path: {ckpt_path}")
    args.ckpt_path = ckpt_path
    
    model, trainer, dls = config(args)
    seed_everything(args.seed, workers=True)

    

    final_model_path = f"./{workspace}/{args.ds.lower()}/crt_{args.loss.lower()}_mlp_epoch{args.epoch}/{args.seed}/checkpoints/final.ckpt"
    if not os.path.exists(final_model_path):
        trainer.fit(model=model, train_dataloaders=dls['train'], val_dataloaders=dls['val'])
    
    ## save the new checkpoint
    if args.mlp:
        ckpt_path = f"./{workspace}/{args.ds.lower()}/crt_{args.loss.lower()}_mlp_epoch{args.epoch}/{args.seed}/checkpoints/best.ckpt"
    else:
        ckpt_path = f"./{workspace}/{args.ds.lower()}/crt_{args.loss.lower()}_epoch{args.epoch}/{args.seed}/checkpoints/best.ckpt"



    # from eval_LT import config as eval_config
    # from eval_LT import grouped_BA
    # args.ckpt_path = ckpt_path
    # args.loss = "crt_rg_330_dpl0.9_epoch100"
    # eval_model, _, _, _, _ = eval_config(args)
    # class_freq = [6705, 1113, 1099, 514, 327, 142, 115]
    # long_tail_split = [1000, 20]
    # grouped_BA(dls['test'], eval_model, class_freq, long_tail_split)


    trainer.test(model=model, ckpt_path=ckpt_path, dataloaders=dls['test'])
    

    # model = pl_warpper.PL_Adam.load_from_checkpoint(args.ckpt_path, net=net, num_classes=num_classes, training_opt=training_opt).net

    # from eval_LT import grouped_BA
    # class_freq = [6705, 1113, 1099, 514, 327, 142, 115]
    # long_tail_split = [1000, 20]
    # grouped_BA(dls['test'], model.net.cuda(), class_freq, long_tail_split)
    

if __name__ == "__main__":
    # torch.set_float32_matmul_precision("high")
    main()
