import os
from torch import optim, nn, utils, Tensor
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import lightning as L
from torchmetrics import Accuracy, F1Score
from torchmetrics.detection import MeanAveragePrecision
import torch
from sklearn.metrics import confusion_matrix
import torchvision
from lightning.pytorch.strategies import DDPStrategy

from torchmetrics import Metric
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR
import argparse
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers

CHECKPOINT_PATH = "/home/jusun/peng0347/ReGrouping/pretrained_models/"

from dataset_simclr import ham, imagenetLT, inat18, nihLT, eyepacs


class SimCLR(L.LightningModule):
    def __init__(self, hidden_dim, lr, temperature, weight_decay, max_epochs=500):
        super().__init__()
        self.save_hyperparameters()
        assert self.hparams.temperature > 0.0, "The temperature must be a positive float!"
        # Base model f(.)
        self.convnet = torchvision.models.resnet50(
            pretrained=False, num_classes=4 * hidden_dim
        )  # num_classes is the output size of the last linear layer
        # The MLP for g(.) consists of Linear->ReLU->Linear
        self.convnet.fc = nn.Sequential(
            self.convnet.fc,  # Linear(ResNet output, 4*hidden_dim)
            nn.ReLU(inplace=True),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        # self.convnet = torch.compile(self.convnet)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.max_epochs, eta_min=self.hparams.lr / 50
        )
        return [optimizer], [lr_scheduler]

    def info_nce_loss(self, batch, mode="train"):
        imgs = batch
        imgs = torch.cat(imgs, dim=0)

        # Encode all images
        feats = self.convnet(imgs)
        # Calculate cosine similarity
        cos_sim = F.cosine_similarity(feats[:, None, :], feats[None, :, :], dim=-1)
        # Mask out cosine similarity to itself
        self_mask = torch.eye(cos_sim.shape[0], dtype=torch.bool, device=cos_sim.device)
        cos_sim.masked_fill_(self_mask, -9e15)
        # Find positive example -> batch_size//2 away from the original example
        pos_mask = self_mask.roll(shifts=cos_sim.shape[0] // 2, dims=0)
        # InfoNCE loss
        cos_sim = cos_sim / self.hparams.temperature
        nll = -cos_sim[pos_mask] + torch.logsumexp(cos_sim, dim=-1)
        nll = nll.mean()

        # Logging loss
        self.log(mode + "_loss", nll, sync_dist=True)
        # Get ranking position of positive example
        comb_sim = torch.cat(
            [cos_sim[pos_mask][:, None], cos_sim.masked_fill(pos_mask, -9e15)],  # First position positive example
            dim=-1,
        )
        sim_argsort = comb_sim.argsort(dim=-1, descending=True).argmin(dim=-1)
        # Logging ranking metrics
        self.log(mode + "_acc_top1", (sim_argsort == 0).float().mean(), sync_dist=True)
        self.log(mode + "_acc_top5", (sim_argsort < 5).float().mean(), sync_dist=True)
        self.log(mode + "_acc_mean_pos", 1 + sim_argsort.float().mean(), sync_dist=True)

        return nll

    def training_step(self, batch, batch_idx):
        return self.info_nce_loss(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        self.info_nce_loss(batch, mode="val")
        
        
    
def train_simclr(dls, max_epochs=500, args=None, **kwargs):
    tb_logger = pl_loggers.TensorBoardLogger(f'{CHECKPOINT_PATH}/', name=args.ds.lower(), version="simclr_ddp_w_test")
    trainer = L.Trainer(
        default_root_dir=os.path.join(CHECKPOINT_PATH, "SimCLR"),
        # gpus=1 if str(device) == "cuda:0" else 0,
        devices="auto",
        precision="16-mixed",
        accelerator="gpu",
        # strategy=DDPStrategy(find_unused_parameters=False),
        logger= tb_logger,
        max_epochs=max_epochs,
        callbacks=[
            ModelCheckpoint(mode="max", 
                            monitor="val_acc_top5",
                            filename="best",
                            save_top_k=1,
                            save_last=True),
            LearningRateMonitor("epoch"),
        ],
        
        # progress_bar_refresh_rate=1,
    )
    # trainer.logger._default_hp_metric = None  # Optional logging argument that we don't need

    # Check whether pretrained model exists. If yes, load it and skip training
    # pretrained_filename = os.path.join(CHECKPOINT_PATH, "SimCLR.ckpt")
    ckpt_path = f"{CHECKPOINT_PATH}/{args.ds}/simclr_ddp_w_test/checkpoints/last.ckpt"
    
    if not os.path.exists(ckpt_path):
        ckpt_path = None
    
    # if os.path.isfile(ckpt_path):
    #     print(f"Found pretrained model at {pretrained_filename}, loading...")
    #     # Automatically loads the model with the saved hyperparameters
    #     model = SimCLR.load_from_checkpoint(ckpt_path)
    # else:
    #     model = SimCLR(max_epochs=max_epochs, **kwargs)
    
    model = SimCLR(max_epochs=max_epochs, **kwargs)
    
    trainer.fit(model, dls['train'], dls['train'], ckpt_path=ckpt_path)
    # Load best checkpoint after training
    model = SimCLR.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)

    return model


if __name__ == "__main__":
    import os
    torch.set_float32_matmul_precision('medium')
    seed_everything(42, workers=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    args = parser.parse_args()
    
    bs=400
    
    if args.ds.lower() == "ham":
        dls = ham.get_ham_loaders_full(bs=bs)
    # elif args.ds.lower() == "imagenetlt":
    #     dls = ham.get_ham_loaders_full(bs=bs)
    elif args.ds.lower() == "inat18":
        dls = inat18.get_inat18_loaders_full(bs=bs)
    elif args.ds.lower() == "nihlt":
        dls = nihLT.get_nihlt_loaders_full(bs=bs)
    elif args.ds.lower() == "eyepacs":
        dls = eyepacs.get_eyepacs_loaders_full(train_shuffle=False)
    else:
        exit(f"dataset {args.ds.lower()} not found")
        
    simclr_model = train_simclr(
        dls, args=args, hidden_dim=128, lr=5e-4, temperature=0.07, weight_decay=1e-4, max_epochs=500
    )