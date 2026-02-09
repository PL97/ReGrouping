from turtle import forward
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import Tensor
import numpy as np

class NuclearLossFunc(nn.Module):
    def __init__(self):
        super(NuclearLossFunc, self).__init__() 
        return
    def forward(self,mat):
        loss = torch.zeros([1]).cuda()
        total_batch, total_channel, Sx, Sy = mat.size()
        mat = mat.view(-1,Sx,Sy) 
        mat_trans = torch.transpose(mat,1,2)
        m_total = torch.bmm(mat_trans,mat)
        loss = m_total.sum(0).trace()
        loss /= (total_batch*total_channel) #Review this line
        return loss

def distillation(y, teacher_scores, labels, T, alpha):
    p = F.log_softmax(y/T, dim=1)
    q = F.softmax(teacher_scores/T, dim=1)
    l_kl = F.kl_div(p, q, size_average=False) * (T**2) / y.shape[0]
    l_ce = F.cross_entropy(y, labels)
    return l_kl * alpha + l_ce * (1. - alpha)


class Cross_Entropy_with_Temp(nn.Module):
    def __init__(self, temperature):
            super(Cross_Entropy_with_Temp, self).__init__()
            self.temperature = temperature
            self.ce = nn.CrossEntropyLoss(reduction='sum')
    
    def set_temperature(self, temperature):
        self.temperature = temperature

    def get_temperature(self):
        return self.temperature
    
    def cool(self):
        self.temperature /= 2

    def forward(self, inputs, labels):
        return self.ce(inputs/self.temperature, labels)



class SPLLoss(nn.NLLLoss):
    def __init__(self, *args, n_samples=0, **kwargs):
        super(SPLLoss, self).__init__(*args, **kwargs)
        self.threshold = 0.1
        self.growing_factor = 1.3

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        super_loss = nn.functional.nll_loss(input, target, reduction="none")
        self.v = self.spl_loss(super_loss)
        return (super_loss * v).mean()

    def increase_threshold(self):
        self.threshold *= self.growing_factor

    def spl_loss(self, super_loss):
        v = super_loss < self.threshold
        return v.int()

def focal_loss(labels, logits, alpha, gamma):
    """Compute the focal loss between `logits` and the ground truth `labels`.
    Focal loss = -alpha_t * (1-pt)^gamma * log(pt)
    where pt is the probability of being classified to the true class.
    pt = p (if true class), otherwise pt = 1 - p. p = sigmoid(logit).
    Args:
      labels: A float tensor of size [batch, num_classes].
      logits: A float tensor of size [batch, num_classes].
      alpha: A float tensor of size [batch_size]
        specifying per-example weight for balanced cross entropy.
      gamma: A float scalar modulating loss from hard and easy examples.
    Returns:
      focal_loss: A float32 scalar representing normalized total loss.
    """    
    BCLoss = F.binary_cross_entropy_with_logits(input = logits, target = labels,reduction = "none")

    if gamma == 0.0:
        modulator = 1.0
    else:
        modulator = torch.exp(-gamma * labels * logits - gamma * torch.log(1 + 
            torch.exp(-1.0 * logits)))

    loss = modulator * BCLoss

    weighted_loss = alpha * loss
    focal_loss = torch.sum(weighted_loss)

    focal_loss /= torch.sum(labels)
    return focal_loss


def CB_loss(labels, logits, samples_per_cls, no_of_classes, loss_type, beta, gamma, device):
    """Compute the Class Balanced Loss between `logits` and the ground truth `labels`.
    Class Balanced Loss: ((1-beta)/(1-beta^n))*Loss(labels, logits)
    where Loss is one of the standard losses used for Neural Networks.
    Args:
      labels: A int tensor of size [batch].
      logits: A float tensor of size [batch, no_of_classes].
      samples_per_cls: A python list of size [no_of_classes].
      no_of_classes: total number of classes. int
      loss_type: string. One of "sigmoid", "focal", "softmax".
      beta: float. Hyperparameter for Class balanced loss.
      gamma: float. Hyperparameter for Focal loss.
    Returns:
      cb_loss: A float tensor representing class balanced loss
    """
    effective_num = 1.0 - np.power(beta, samples_per_cls)
    weights = (1.0 - beta) / np.array(effective_num)
    weights = weights / np.sum(weights) * no_of_classes

    labels_one_hot = F.one_hot(labels, no_of_classes).float()
    labels_one_hot = labels_one_hot.to(device)

    weights = torch.tensor(weights).float()
    weights = weights.unsqueeze(0)
    weights = weights.repeat(labels_one_hot.shape[0],1).to(device)
    weights = weights* labels_one_hot
    weights = weights.sum(1)
    weights = weights.unsqueeze(1)
    weights = weights.repeat(1,no_of_classes)

    if loss_type == "focal":
        cb_loss = focal_loss(labels_one_hot, logits, weights, gamma)
    elif loss_type == "sigmoid":
        cb_loss = F.binary_cross_entropy_with_logits(input = logits,target = labels_one_hot, weights = weights)
    elif loss_type == "softmax":
        pred = logits.softmax(dim = 1)
        cb_loss = F.binary_cross_entropy(input = pred, target = labels_one_hot, weight = weights)
    return cb_loss


def softmax(x):
    # Numerically stable softmax implementation
    exp_x = torch.exp(x - torch.max(x, dim=1, keepdim=True)[0])
    return exp_x / exp_x.sum(dim=1, keepdim=True)


def log_softmax(x):
    # Subtract the max for numerical stability (axis=1 for per-row maxima)
    x_max, _ = torch.max(x, dim=1, keepdim=True)
    x_stable = x - x_max
    logsumexp = np.log(np.exp(x_stable).sum())
    return x_stable - logsumexp

class DP_loss(nn.Module):
    def __init__(self, matrix, C):
            super(DP_loss, self).__init__()
            self.matrix = matrix.float()
            self.C = C
            self.logsoftmax = nn.LogSoftmax()

    def forward(self, inputs, labels):
        labels = F.one_hot(labels, num_classes=self.C).float()
        loss = -labels @ self.matrix @ self.logsoftmax(inputs).T 
        return torch.diagonal(loss)

    
if __name__ == "__main__":
    import torch
    cp = 0.1 ## higher the less important it is
    # rg_m = [[0., 1., 1., 1.], [1., 0., 1., 1.], [1., 1., 0., cp], [1., 1., cp, 0.]]
    rg_m = torch.zeros(4, 4)
    for i in range(4):
        rg_m[i, i] = 1.
    
    rg_m[2, 3] = cp
    rg_m[3, 2] = cp
    # rg_m /= torch.sum(rg_m, dim=1)
    print(rg_m)
    rg_loss = DP_loss(rg_m, C=4)

    true = [0, 3]

    pred = [
        [0, 0.1, 0.1, 0.8],
        # [0, 0, 1, 0],
        # [0.2, 0.1, 0.1, 0.],
        # [0, 0, 0.9, 0.1],
        [0, 0, 0, 1]
    ]

    true = torch.tensor(true).long().reshape(-1, )
    pred = torch.tensor(pred)
    print(true.shape, pred.shape)

    loss = rg_loss(pred, true)
    print(loss)
    
    ce = nn.CrossEntropyLoss(reduction='none')
    ce_loss = ce(pred, true)
    
    print(ce_loss)
    print(torch.sum(ce_loss))
    