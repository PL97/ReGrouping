import os
from torch import optim, nn, utils, Tensor
from torchvision.transforms import ToTensor
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning import loggers as pl_loggers
import torch
import torchvision
import argparse

from models import pl_warpper, models
from dataset import eyepacs, imagenetLT, inat18, eyepacs_bin, ham, ham_bin, nihLT
from configs.Adam.config_imagenetlt import config_training_opt as imagenetlt_config
from configs.Adam.config_eyepacs import config_training_opt as eyepacs_config
# from configs.Adam.config_inat18 import config_training_opt as inat18_config
from configs.Adam.config_nihlt import config_training_opt as nihlt_config
from configs.Adam.config_ham import config_training_opt as ham_config
# from configs.Adam.config_ham_bin import config_training_opt as ham_bin_config
# from configs.Adam.config_eyepacs_bin import config_training_opt as eyepacs_bin_config
from utils.baseline_loss import FocalLoss, LDAMLoss, LALoss
from lightning.pytorch import Trainer, seed_everything



workspace = "workspace_adam"


def config(args, log=True):

    if args.ds.lower() == "imagenetlt":
        training_opt = imagenetlt_config()
    elif args.ds.lower() == "ham":
        training_opt = ham_config()
    # elif args.ds.lower() == "ham_bin":
    #     training_opt = ham_bin_config()
    elif args.ds.lower() == "nihlt":
        training_opt = nihlt_config()
    # elif args.ds.lower() == "inat18":
    #     training_opt = inat18_config()
    elif args.ds.lower() == "eyepacs":
        training_opt = eyepacs_config()
    # elif args.ds.lower() == "eyepacs_bin":
    #     training_opt = eyepacs_bin_config()
    else:
        exit(f"Dataset {args.ds.lower()} not found!")
        
    train_label_freq_map = training_opt['stats']['train']['label distribution']
    class_freq = [train_label_freq_map[x] for x in range(training_opt["num_classes"])]
    if args.loss.lower() == "ce" or args.loss.lower() == "ros" or args.loss.lower() == "rus":
        training_opt["criterion"] = nn.CrossEntropyLoss()
    elif args.loss.lower() == "wce":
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

    dls = training_opt["dls"]
    stats = training_opt["stats"]
    num_classes = training_opt["num_classes"]
    bs = training_opt["bs"]
    num_epochs = training_opt["num_epochs"]
    input_shape = training_opt["input_shape"]

    # net = models.clipclf(num_classes=num_classes)
    # net = models.ResNet(num_layers=50, num_classes=num_classes, input_shape=input_shape, pretrained=args.tl)
    
    
    net = torchvision.models.resnet50(pretrained=args.tl)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    
    model = pl_warpper.PL_Adam(net=net, num_classes=num_classes, training_opt=training_opt)

    tb_logger = pl_loggers.TensorBoardLogger(f'{workspace}/', name=args.ds.lower(), version=args.loss.lower()+f"/{args.seed}/") if log else None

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
    parser.add_argument('-max_m', '--max_m', type=float, default=0.5, required=False, help='ldam max_m')
    parser.add_argument('-s', '--s', type=float, default=30, required=False, help='ldam s')
    parser.add_argument('-gamma', '--gamma', type=float, default=2, required=False, help='ldam focal gamma')
    parser.add_argument('-tro', '--tro', type=float, default=1, required=False, help='la tro')
    parser.add_argument('-seed', '--seed', type=float, default=1, required=False, help='random seed')
    parser.add_argument('-tl', '--tl', action='store_true', help='transfer learning from imagenet')
    args = parser.parse_args()

    
    if os.path.exists(f"./{workspace}/{args.ds.lower()}/{args.loss.lower()}/{args.seed}/checkpoints/last.ckpt"):
        checkpoint_path = f"./{workspace}/{args.ds.lower()}/{args.loss.lower()}/{args.seed}/checkpoints/last.ckpt"
    else:
        checkpoint_path = None
    model, dls, trainer = config(args)
    seed_everything(args.seed, workers=True)
    
    trainer.fit(model=model, train_dataloaders=dls['train'], val_dataloaders=dls['val'], ckpt_path=checkpoint_path)

    trainer.test(model=model, ckpt_path=f"./{workspace}/{args.ds.lower()}/{args.loss.lower()}/{args.seed}/checkpoints/best.ckpt", dataloaders=dls['test'])


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()