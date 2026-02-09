import os
from torch import optim, nn, utils, Tensor
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import lightning as L
from torchmetrics import Accuracy, F1Score
from torchmetrics.detection import MeanAveragePrecision
import torch
from sklearn.metrics import confusion_matrix

from torchmetrics import Metric
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR

class BAcc(Metric):
    def __init__(self, **kwargs):
        num_classes = kwargs.pop("num_classes")   # ← remove before super()
        super().__init__()                        # ← do NOT pass kwargs
        
        self.add_state("correct", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("total", default=torch.zeros(num_classes), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        preds = F.softmax(preds, dim=1)
        preds = preds.argmax(dim=1)

        if preds.shape != target.shape:
            raise ValueError("preds and target must have the same shape")

        for i in range(self.total.shape[0]):
            self.correct[i] += torch.sum(preds[target == i] == i)
            self.total[i] += torch.sum(target == i)

    def compute(self) -> Tensor:
        return torch.mean(self.correct.float() / self.total)


class BAcc_from_pred(BAcc):
    def update(self, preds: Tensor, target: Tensor) -> None:
        if preds.shape != target.shape:
            raise ValueError("preds and target must have the same shape")

        for i in range(self.total.shape[0]):
            self.correct[i] += torch.sum(preds[target == i] == i)
            self.total[i] += torch.sum(target == i)

        


# define the LightningModule
class PL_Warpper(L.LightningModule):
    def __init__(self, net, num_classes, training_opt):
        super().__init__()
        self.net = net
        self.lr = training_opt["lr"]
        self.criterion = training_opt["criterion"]
        self.num_epochs = training_opt["num_epochs"]
        self.clf_metrics = {
            split:{
                "Acc@1": Accuracy(task="multiclass", num_classes=num_classes, top_k=1, average="macro"),
                # "Acc@5": Accuracy(task="multiclass", num_classes=num_classes, top_k=5, average="macro"),
                # "BAcc": BAcc(num_classes=num_classes, full_state_update=True),
            } for split in ["train", "val", "test"]
        }


    def _step_shared(self, batch, split="train"):
        # this is the validation loop
        x, y = batch
        y_hat = self.net(x)
        
        loss = self.criterion(y_hat, y)
        

        with torch.no_grad():
            self.log(f"{split}_loss", loss, prog_bar=True)
            # calculate the eval metrics
            for v in self.clf_metrics[split].keys():
                self.clf_metrics[split][v].to(self.device)
                self.clf_metrics[split][v].update(y_hat, y)
        return loss


    def on_train_batch_start(self, batch, batch_idx):
        # Log the learning rate
        lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log('lr', lr, on_step=True, on_epoch=False, prog_bar=True)

    def training_step(self, batch, batch_idx):
        loss = self._step_shared(batch, split="train")
        return loss

    def validation_step(self, batch, batch_idx):
        self._step_shared(batch, split="val")
    
    def test_step(self, batch, batch_idx):
        self._step_shared(batch, split="test")
    
    
    def _epoch_end_shared(self, split="train"):
        for v in self.clf_metrics[split].keys():
            score = self.clf_metrics[split][v].compute()
            self.log(f'{split}_{v}', score, prog_bar=True)
            # Reset metric for the next epoch
            # self.clf_metrics[split][v].reset()

    def on_train_epoch_end(self, unused=None):
        self._epoch_end_shared(split="train")

    def on_validation_epoch_end(self, unused=None):
        self._epoch_end_shared(split="val")
        
    def on_test_epoch_end(self, unused=None):
        self._epoch_end_shared(split="test")

            

    def configure_optimizers(self):
        # optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        optimizer = torch.optim.SGD(self.net.parameters(), self.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        # scheduler = StepLR(optimizer, 30, gamma=0.1, last_epoch=-1, verbose='deprecated')
        scheduler_config = {
            # REQUIRED: The scheduler instance
            'scheduler': scheduler,
            # The unit of the scheduler's step size, could be 'epoch' or 'step'
            'interval': 'epoch',  # or 'step' for step-wise updates
            # How many epochs/steps should pass between calls to `scheduler.step()`. Default: 1
            'frequency': 1,
            # Metric to monitor for schedulers like `ReduceLROnPlateau`
            # 'monitor': 'val_loss', # If your scheduler requires to monitor a value, like `ReduceLROnPlateau`
            # If the scheduler should be called after the optimizer has been updated
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}


class PL_AdamW(PL_Warpper):
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        scheduler_config = {
            'scheduler': scheduler,
            'interval': 'epoch',  # or 'step' for step-wise updates
            'frequency': 1,
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}
    
    
class PL_rg_Warpper(PL_Warpper):
    def __init__(self, net, num_classes, training_opt):
        super().__init__(net, num_classes, training_opt)
        ## update metrics
        self.clf_metrics = {
            split:{
                "Acc@1": BAcc_from_pred(num_classes=num_classes, full_state_update=True),
            } for split in ["train", "val", "test"]
        }
        self.label_map = training_opt['label_map']
    def _step_shared(self, batch, split="train"):
        # this is the validation loop
        if len(batch) > 2:
            x, y, aug_y = batch
            y_hat = self.net(x)
            loss = self.criterion(y_hat, aug_y)
        else:
            x, y = batch
            y_hat = self.net(x)
            loss = -1
        
        y_hat = y_hat.argmax(dim=1)
        # y_hat = torch.tensor(map(self.label_map, y_hat))
        # y_hat = y_hat.map(lambda x: self.label_map[x])
        y_hat = torch.tensor([self.label_map[tmp_y_hat.item()] for tmp_y_hat in y_hat]).to(x.device)

        with torch.no_grad():
            self.log(f"{split}_loss", loss, prog_bar=True)
            # calculate the eval metrics
            for v in self.clf_metrics[split].keys():
                self.clf_metrics[split][v].to(self.device)
                self.clf_metrics[split][v].update(y_hat, y)
        return loss
    
    
class PL_rg_AdamW(PL_rg_Warpper):
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        scheduler_config = {
            'scheduler': scheduler,
            'interval': 'epoch',  # or 'step' for step-wise updates
            'frequency': 1,
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}


class PL_Adam(PL_Warpper):
    def configure_optimizers(self):
        optimizer = optim.Adam(self.net.parameters(), lr=1e-4)
        # scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        return {'optimizer': optimizer}

class PL_rg_Adam(PL_rg_Warpper):
    def configure_optimizers(self):
        optimizer = optim.Adam(self.net.parameters(), lr=1e-4)
        return {'optimizer': optimizer}
    

class PL_SGD(PL_Warpper):
    def configure_optimizers(self):
        #  momentum: 0.9, weight_decay: 0.0005
        optimizer = optim.SGD(self.net.parameters(), lr=self.lr, weight_decay=5e-4, momentum=0.9)
        scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        scheduler_config = {
            'scheduler': scheduler,
            'interval': 'epoch',  # or 'step' for step-wise updates
            'frequency': 1,
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}
    
class PL_rg_SGD(PL_rg_Warpper):
    def configure_optimizers(self):
        optimizer = optim.SGD(self.net.parameters(), lr=self.lr, weight_decay=5e-4, momentum=0.9)
        scheduler = CosineAnnealingLR(optimizer, self.num_epochs, eta_min=0)
        scheduler_config = {
            'scheduler': scheduler,
            'interval': 'epoch',  # or 'step' for step-wise updates
            'frequency': 1,
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}
    
    