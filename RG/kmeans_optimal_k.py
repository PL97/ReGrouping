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
from sklearn.metrics import silhouette_score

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

def find_best_k(features, k_min=2, k_max=10):
    best_k = k_min
    best_score = -1
    for k in range(k_min, k_max+1):
        kmeans = MiniBatchKMeans(n_clusters=k, batch_size=100, random_state=42)
        cluster_labels = kmeans.fit_predict(features)
        try:
            score = silhouette_score(features, cluster_labels)
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_k = k
    return best_k

def load_data():
    parser = argparse.ArgumentParser()
    parser.add_argument('-ds', '--ds', type=str, required=True, help='Dataset')
    args = parser.parse_args()

    if args.ds.lower() == "imagenetlt":
        base_dir = "/scratch.global/peng0347/imagenet2014/"
        df_train = pd.read_csv(f"{base_dir}/ImageNet_LT_train.txt", sep=" ", header=0, names=['path', 'label'])
    elif args.ds.lower() == "eyepacs":
        df_trainval = pd.read_csv("~/../shared/eyepacs/train.csv")
        idx_train, idx_val = stratfy_sampling(df_trainval.label, ratio=0.2)
        # df_val = df_trainval.iloc[idx_val].reset_index(drop=True)
        df_train = df_trainval.iloc[idx_train].reset_index(drop=True)
    elif args.ds.lower() == "ham":
        df = pd.read_csv("~/../shared/HAM/HAM10000.csv")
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
        

    data_dir = f"../extracted_features/simclr/{args.ds.lower()}/"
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
    rg_threshold = 1000
    # for i in range(10):
    for i in tqdm(range(len(set(labels)))):
        if count_map[i] >= rg_threshold:
            feats_i = features[labels == i]
            
            # Dimensionality reduction (optional, improves silhouette reliability)
            pca_feats = PCA(n_components=min(20, feats_i.shape[1])).fit_transform(MinMaxScaler().fit_transform(feats_i))
            
            # Auto-select best k
            best_k = find_best_k(pca_feats, k_min=2, k_max=min(10, count_map[i] // rg_threshold + 2))
            
            print(f"Class {i}: Best K = {best_k}")
            
            clusterpipe = Pipeline([
                ("scale_step", MinMaxScaler()),
                ("dimred_step", PCA(n_components=20)), 
                ("cluster_step", MiniBatchKMeans(n_clusters=best_k, batch_size=100, random_state=42))
            ])
            X_new = clusterpipe.fit_predict(feats_i)
            new_labels[labels == i] = X_new + count
            count += len(set(X_new))
            
        else:
            print(count)
            new_labels[labels==i] = count
            count += 1
            
    df_train['aug_label'] = new_labels
    print(len(set(df_train.label)))
    
    df_train.to_csv(f"{args.ds.lower()}_train_optimal_k.csv")
            


if __name__ == "__main__":
    seed_everything(42, workers=True)
    load_data()