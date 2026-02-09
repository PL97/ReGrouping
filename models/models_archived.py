import torch.nn as nn
from torchvision.models import vgg16, resnet18
import torch
import torch.nn.functional as F
import numpy as np
import clip
import torchvision.models as models
from res import create_model



class shared(nn.Module):
    def __init__(self):
        super(shared, self).__init__()
    
    def init_clf(self, input_shape, num_classes, mlp=False):
        ## get output features
        with torch.no_grad():
            test_input = torch.randn(input_shape)
            test_output = self.features(test_input)
            output_flatten_size = np.prod(test_output.shape)
            
        ## choose classifier: MLP or Linear
        self.fc_layers = MLP(input_dim=output_flatten_size, hidden_dim=2048, num_layers=3, output_dim=num_classes) if mlp else \
                        nn.Linear(output_flatten_size, num_classes, bias=False)


    def forward(self, x):
        conv_features = self.features(x)
        flatten = conv_features.view(conv_features.size(0), -1)
        fc = self.fc_layers(flatten)
        return fc     

class ResNet(shared):
    def __init__(self, num_classes=10, num_layers=18, grayscale=False, pretrained=True, input_shape=(1, 1, 32, 32), freeze_feature=False, mlp=False, poolSize=4):
        super(ResNet, self).__init__()
        self.poolSize = poolSize
        # resnets = {
        #     18: models.resnet18, 
        #     34: models.resnet34,
        #     50: models.resnet50, 
        #     101: models.resnet101,
        #     152: models.resnet152}
        
        # self.base_model = resnets[num_layers](pretrained=pretrained)
        self.features = create_model(num_layers=num_layers)

        if grayscale:
            self.features.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)


        if freeze_feature:
            self.features.requires_grad = False
        
        self.init_clf(input_shape=input_shape, num_classes=num_classes, mlp=mlp)

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=30, num_layers=3, output_dim=1, bias = False):
        super().__init__()
        
        layers = [nn.Linear(input_dim, hidden_dim, bias=bias)]
        for _ in range(num_layers-2):
            layers.append(nn.BatchNorm1d(num_features = hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
        if output_dim == 1:
            layers.append(nn.Linear(hidden_dim, output_dim, bias=bias))
            layers.append(nn.Sigmoid())
        else:
            layers.append(nn.Linear(hidden_dim, output_dim, bias=bias))
        
        
        self.net = nn.Sequential(*layers)
    def forward(self, X):
        return self.net(X)

class clipclf(nn.Module):
    def __init__(self, num_classes=2, mlp=False, freeze_feature=False, device="cuda"):
        super(clipclf, self).__init__()
        model, _ = clip.load('ViT-B/32', device)
        self.model = model.visual.float()
        self.clf = MLP(input_dim=512, hidden_dim=256, num_layers=3, output_dim=num_classes) if mlp else nn.Linear(512, num_classes)
        self.clf.to(device)
        if freeze_feature:
            self.model.requires_grad = False
    
    def forward(self, x):
        x = self.model(x)
        return self.clf(x)

if __name__ == "__main__":
    test_input = torch.randn(2, 3, 32, 32).cuda()
    net = ResNet(num_layers=50, num_classes=100, input_shape=test_input.size(), pretrained=False).cuda()
    # net = clipclf(num_classes=10)
    print(net)
    print(net(test_input).shape)
    print(net.features(test_input).shape)
    
