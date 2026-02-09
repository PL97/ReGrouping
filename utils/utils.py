from operator import floordiv
import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid
from kmeans_pytorch import kmeans
from k_means_constrained import KMeansConstrained
from sklearn.cluster import SpectralClustering
import clip
from torch.utils.data import Dataset
from PIL import Image
from collections import Counter
import torch.nn as nn
from fast_pytorch_kmeans import KMeans


## for clip model
class NonDynamicallyQuantizableLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device=None, dtype=None) -> None:
        super().__init__(in_features, out_features, bias=bias,
                         device=device, dtype=dtype)



def get_img_num_per_cls(cls_num, total_num, imb_type, imb_factor):
    # This function is excerpted from a publicly available code [commit 6feb304, MIT License]:
    # https://github.com/kaidic/LDAM-DRW/blob/master/imbalance_cifar.py
    img_max = total_num / cls_num
    img_num_per_cls = []
    if imb_type == 'exp':
        for cls_idx in range(cls_num):
            num = img_max * (imb_factor**(cls_idx / (cls_num - 1.0)))
            img_num_per_cls.append(int(num))
    elif imb_type == 'step':
        for cls_idx in range(cls_num // 2):
            img_num_per_cls.append(int(img_max))
        for cls_idx in range(cls_num // 2):
            img_num_per_cls.append(int(img_max * imb_factor))
    else:
        img_num_per_cls.extend([int(img_max)] * cls_num)
    return img_num_per_cls


def gen_imbalanced_data(img_num_per_cls, imgList, labelList):
    # This function is excerpted from a publicly available code [commit 6feb304, MIT License]:
    # https://github.com/kaidic/LDAM-DRW/blob/master/imbalance_cifar.py
    new_data = []
    new_targets = []
    targets_np = np.array(labelList, dtype=np.int64)
    classes = np.unique(targets_np)
    # np.random.shuffle(classes)  # remove shuffle in the demo fair comparision
    num_per_cls_dict = dict()
    for the_class, the_img_num in zip(classes, img_num_per_cls):
        num_per_cls_dict[the_class] = the_img_num
        idx = np.where(targets_np == the_class)[0]
        #np.random.shuffle(idx) # remove shuffle in the demo fair comparision
        selec_idx = idx[:the_img_num]
        new_data.append(imgList[selec_idx, ...])
        new_targets.extend([the_class, ] * the_img_num)
    new_data = np.vstack(new_data)
    return (new_data, new_targets)



## pseudo labeling
class CLIP_dataset(Dataset):
    def __init__(self, imageList: list, encoder=None, device=None):
        self.imageList = imageList
        model, preprocess = clip.load(encoder, device=device)
        self.preprocess = preprocess
    def __len__(self):        
        return len(self.imageList)
    
    def __getitem__(self, idx):   
        curImage = self.imageList[idx]
        curImage = self.preprocess(Image.fromarray(curImage.transpose(1, 2, 0)))
        return curImage


def _init_weights(model):
    for module in model.modules():
        # print(name)
        if isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=1.0)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)  
        elif isinstance(module, nn.Linear) or isinstance(module, NonDynamicallyQuantizableLinear):
            module.weight.data.normal_(mean=0.0, std=1.0)
            module.weight.bias = 0
        elif isinstance(module, nn.Conv2d):
        #   nn.init.kaiming_uniform_(m.weight.data,nonlinearity='relu')
            module.weight.data.normal_(mean=0.0, std=1.0)
    


@torch.no_grad()
def myKmeans(images, device, encoder='ViT-B/32', num_clusters=9, random_projection=False,bal_clustering=False,norm_cut=False):
    
    model, preprocess = clip.load(encoder, device=device)
    if random_projection:
        _init_weights(model)
    features = []
    # images = images[:200]
    ds = CLIP_dataset(images, encoder=encoder, device=device)
    dl = torch.utils.data.DataLoader(ds,
                                    batch_size=16,
                                    shuffle=False,
                                    num_workers=16)
    from tqdm import tqdm
    for image in tqdm(dl):
        # image = image
        # image = preprocess(Image.fromarray(image.transpose(1, 2, 0))).unsqueeze(0)
        image = image.to(device)
        image_features = model.encode_image(image)
        features.extend(image_features.detach().cpu().tolist())
    
    ## choose a clustering algorithm
    features = np.array(features)
    if norm_cut:
        cluster_model = SpectralClustering(n_clusters=num_clusters, affinity='nearest_neighbors', \
                                          n_neighbors=int(len(features)/num_clusters))
        cluster_ids_x = cluster_model.fit_predict(features)
        return cluster_ids_x.tolist()
    elif bal_clustering:
        size_equal = int(len(ds)/num_clusters)
        cluster_model = KMeansConstrained(n_clusters=num_clusters, size_min = int(0.8*size_equal), \
                                          size_max = int(1.2*size_equal))
        cluster_ids_x = cluster_model.fit_predict(features)
        return cluster_ids_x.tolist()
    else:
        features = torch.from_numpy(features)
        
        kmeans = KMeans(n_clusters=num_clusters, mode='cosine', verbose=1)
        cluster_ids_x = kmeans.fit_predict(features)
        # cluster_ids_x, cluster_centers = kmeans(X=features, num_clusters=num_clusters, distance='euclidean', device=device)
        return cluster_ids_x.detach().cpu().tolist()
    

def pseudo_labeling(imgList, labelList, device, encoder='ViT-B/32', num_clusters=9, mode='plain', threshold=100, random=False, \
                    balanced=False,norm_cut=False):
    def cluster(imgs, clusters):
        new_labels = myKmeans(np.asarray(imgs), device, encoder=encoder, num_clusters=clusters, bal_clustering=balanced,norm_cut=norm_cut)
        counter_dict = Counter(new_labels)
        counter_dict = dict(sorted(counter_dict.items(), key=lambda item: item[1], reverse=True))
        label_map = dict(zip(counter_dict.keys(), list(range(len(set(new_labels))))))
        new_labels = [label_map[x] for x in new_labels]
        return new_labels
    imgList = np.asarray(imgList)
    labelList = np.asarray(labelList)
    if mode == "plain":
        pseudo_labels = cluster(imgList, num_clusters)
    elif mode == "Aug_threshold":
        counter_dict = Counter(labelList)
        counter_dict = dict(sorted(counter_dict.items(), key=lambda item: item[1], reverse=True))
        label_span = 0
        pseudo_labels = np.zeros(len(labelList))
        for k, v in counter_dict.items():
            tmp_idx = np.where(np.asarray(labelList)==k)[0]
            from math import ceil, floor
            if v >= threshold * 2:
                if random:
                    new_labels = [i//threshold for i in range(len(tmp_idx))]
                    np.random.shuffle(new_labels)
                else:
                    new_labels = cluster(imgList[tmp_idx], v//threshold)
            else:
                new_labels = np.zeros(tmp_idx.shape[0])
            pseudo_labels[tmp_idx] = np.asarray([x + label_span for x in new_labels])
            label_span += len(set(new_labels))

        
        counter_dict2 = Counter(pseudo_labels)
        counter_dict2 = dict(sorted(counter_dict2.items(), key=lambda item: item[1]))

        plt.figure()
        plt.bar(counter_dict2.keys(), counter_dict2.values())
        plt.savefig(f"./label_distribution.png")
        
    pseudo_labels = np.asarray(pseudo_labels)
    print("pseudo_labels",pseudo_labels)
    return pseudo_labels.astype(int)
    # counter = 0
    # for tmp_idx, l in enumerate(labelList):
    #     if l == 1:
    #         labelList[tmp_idx] = 0
    #     elif tmp_idx == idx[counter]:
    #         labelList[tmp_idx] = new_labels[counter] + 1
    #         counter += 1
    #     else:
    #         exit("idx cannot found")
    # return labelList



class UnNormalize(object):
    '''
    unnormalize the image according to the input mean and std
    defult are imagenet mean and std
    '''
    def __init__(self, norm_type, grayscale=False):
        if grayscale:
            mean = [0.5]
            std = [0.5]
        else:
            if norm_type == "imagenet":
                mean = (0.485, 0.456, 0.406)
                std = (0.229, 0.224, 0.225)
            else:
                mean = (0.5, 0.5, 0.5)
                std = (0.5, 0.5, 0.5)
        self.mean = mean
        self.std = std

    def __call__(self, tensor, cwh=True, batch=False):
        for idx, (m, s) in enumerate(zip(self.mean, self.std)):
            if cwh:
                if batch:
                    tensor[:, idx, :, :] = tensor[:, idx, :, :]*s + m
                else:
                    tensor[idx, :, :] = tensor[idx, :, :]*s + m
            else:
                tensor[:, :, idx] = tensor[:, :, idx]*s + m
            # The normalize code -> t.sub_(m).div_(s)
        return tensor

def matplotlib_imshow(img, one_channel=False, unnorm=None):
    if one_channel:
        img = img.mean(dim=0)
    if unnorm != None:
        img = unnorm(img)
    npimg = img.numpy()
    if one_channel:
        plt.imshow(npimg, cmap="Greys")
    else:
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
    

def show_img_grid(images):
    unnorm = UnNormalize()
    grid = make_grid(images)
    images = unnorm(images)
    matplotlib_imshow(grid, one_channel=False, unnorm=None)

def one_hot_embedding(labels, num_classes):
    """Embedding labels to one-hot form.

    Args:
      labels: (LongTensor) class labels, sized [N,].
      num_classes: (int) number of classes.

    Returns:
      (tensor) encoded labels, sized [N, #classes].
    """
    y = torch.eye(num_classes) 
    return y[labels] 



class Normalizer(): 
    def __init__(self, LpNorm=2, tau = 1):
        self.LpNorm = LpNorm
        self.tau = tau
  
    def apply_on(self, model): #this method applies tau-normalization on the classifier layer
        if isinstance(model, nn.DataParallel):
            model = model.module
        else:
            model = model

        for curLayer in [model.fc_layers.weight]: #change to last layer: Done
            curparam = curLayer.data

            curparam_vec = curparam.reshape((curparam.shape[0], -1))
            neuronNorm_curparam = (torch.linalg.norm(curparam_vec, ord=self.LpNorm, dim=1)**self.tau).detach().unsqueeze(-1)
            scalingVect = torch.ones_like(curparam)    
            
            idx = neuronNorm_curparam == neuronNorm_curparam
            idx = idx.squeeze()
            tmp = 1 / (neuronNorm_curparam[idx].squeeze())
            for _ in range(len(scalingVect.shape)-1):
                tmp = tmp.unsqueeze(-1)

            scalingVect[idx] = torch.mul(scalingVect[idx], tmp)
            curparam[idx] = scalingVect[idx] * curparam[idx]
        model = nn.DataParallel(model)