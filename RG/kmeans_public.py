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


def load_data():
    data_dir = "../extracted_features/imagenetLT/"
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

    
    base_dir = "/scratch.global/peng0347/imagenet2014/"
    df_train = pd.read_csv(f"{base_dir}/ImageNet_LT_train.txt", sep=" ", header=0, names=['path', 'label'])
    
    labels = df_train.label
    count_map = Counter(labels)
    
    new_labels = np.zeros(labels.shape[0])
    count = 0
    rg_threshold = 100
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
    
    df_train.to_csv("imagenetlt_train.csv")
            
    
    
    
    
            

    
    
        
        
        
    
    
    
    


if __name__ == "__main__":
    load_data()