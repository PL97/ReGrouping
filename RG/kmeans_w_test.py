import torch
import numpy as np
# from kmeans_pytorch import kmeans
from sklearn.cluster import MiniBatchKMeans
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import pandas as pd
from collections import Counter
from tqdm import tqdm
import argparse
from lightning.pytorch import Trainer, seed_everything
import sys

sys.path.append("../")
sys.path.append("./")
from dataset.base import base_dataset, stratfy_sampling

lesion_to_num = {'nv': 0,
        'mel': 1,
        'bkl': 2,
        'bcc': 3,
        'akiec': 4,
        'vasc': 5,
        'df': 6}

CLASSES = [
            'No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Nodule',
            'Mass', 'Pneumothorax', 'Consolidation', 'Pleural_Thickening',
            'Cardiomegaly', 'Fibrosis', 'Edema', 'Tortuous Aorta', 'Emphysema',
            'Pneumonia', 'Calcification of the Aorta', 'Pneumoperitoneum', 'Hernia',
            'Subcutaneous Emphysema', 'Pneumomediastinum'
]


def load_data():
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    parser.add_argument('-rg_threshold', '--rgt', type=int, required=True, help='Dataset')
    args = parser.parse_args()

    if args.ds.lower() == "imagenetlt":
        base_dir = "/scratch.global/peng0347/ImageNet2012/"
        df_train = pd.read_csv(f"{base_dir}/ImageNet_LT/ImageNet_LT_train.txt", sep=" ", header=0, names=['path', 'label'])
    elif args.ds.lower() == "eyepacs":
        df_trainval = pd.read_csv("/home/jusun/shared/eyepacs/train.csv")
        idx_train, idx_val = stratfy_sampling(df_trainval.label, ratio=0.2)
        # df_val = df_trainval.iloc[idx_val].reset_index(drop=True)
        df_train = df_trainval.iloc[idx_train].reset_index(drop=True)
    elif args.ds.lower() == "ham":
        df = pd.read_csv("/home/jusun/shared/HAM/HAM10000.csv")
        df.dx = df.dx.map(lambda x: lesion_to_num[x])
        df=df.rename(columns = {'dx':'label'})
        idx_train, idx_test = stratfy_sampling(df.label, ratio=0.2)
        df_tmp = df.iloc[idx_train].reset_index(drop=True)
        idx_train, idx_val = stratfy_sampling(df_tmp.label, ratio=0.2)
        df_train = df_tmp.iloc[idx_train].reset_index(drop=True)
    elif args.ds.lower() == "inat18":
        tmp_base_dir = "/scratch.global/peng0347/inat2018/zip_files/"
        df_train = pd.read_csv(f"{tmp_base_dir}/iNaturalist18_train.txt", sep=" ", header=0, names=['path', 'label'])
        df_train.path = tmp_base_dir + df_train.path
    elif args.ds.lower() == "nihlt":
        base_dir = "/scratch.global/peng0347/NIHLT/"
    
        df_train = pd.read_csv(f"{base_dir}/nih-cxr-lt_single-label_train.csv")    
        train_path = df_train['id'].apply(lambda x: os.path.join("/scratch.global/peng0347/NIHLT/images/", x)).values.tolist()
        train_label = df_train[CLASSES].idxmax(axis=1).apply(lambda x: CLASSES.index(x)).values
        df_train['path'] = train_path
        df_train['label'] = train_label
        
    source = "simclr"

    data_dir = f"../extracted_features/{source}/{args.ds.lower()}_w_test/"
    dirs = os.listdir(data_dir)
    print(len(dirs))
    print(dirs)
    features = []
    for i in range(len(dirs)):
        tmp = np.load(f"{data_dir}/split_{i+1}.npz")['arr_0']
        features.extend(tmp)

    features = np.asarray(features)
    print(features.shape)

    x = torch.from_numpy(features).float()

    

    labels = df_train.label
    count_map = Counter(labels)
    
    new_labels = np.zeros(labels.shape[0])
    count = 0
    # rg_threshold = 1000
    rg_threshold = args.rgt
    # for i in range(10):
    for i in tqdm(range(len(set(labels)))):
        if count_map[i] >= rg_threshold:
            steps = [
            ("scale_step", MinMaxScaler()),
            ("dimred_step", PCA(n_components=20)), 
            ("cluster_step", MiniBatchKMeans(n_clusters=count_map[i]//rg_threshold, batch_size=100))
            ]
            clusterpipe = Pipeline(steps)
            X_new = clusterpipe.fit_predict(features[labels==i])
            new_labels[labels==i] = X_new + count
            print(count, count+np.amax(X_new))
            count += len(set(X_new))
            
        else:
            print(count)
            new_labels[labels==i] = count
            count += 1
            
    df_train['aug_label'] = new_labels
    print(len(set(df_train.label)))
    
    source = source +"_w_test"
    base_dir = f"{args.ds}/{source}/{rg_threshold}/"
    os.makedirs(base_dir, exist_ok=True)
    df_train.to_csv(f"{base_dir}/{args.ds.lower()}_train.csv")
            


if __name__ == "__main__":
    seed_everything(42, workers=True)
    load_data()