## Dataset
| dataset | num classes | imbalance ratio |
| --------------- |:---------------:| --------------:|
| imagenetlt    | 1000    | -   |
| inaturalist 2018    | 8142    | -   |
| ham 10000    | 7    | -   |
| eyepacs    | 5    | -   |


## Comparision methods
- empirical risk minimization
    - cross entropy
- hard negative mining
    - focal loss

- reweighting
    - weighted cross entropy

- margin-based
    - LDAM
    - $\tau_\text{norm}$ (optional)

- decoupling feature representation and classifier training
    - cRT

- **Regrouping**
    - w/o extra pretrained model
        - random projection
        - self supervised-based methods
    - w/ extra pretrained model
        - clip

    - clustering algorithm
        - hirerachy clustering (reduce the hyper-parameter of k in kmeans, and also offer flexible cluster size)
        - kmeans


___
- very specific training configs (task specific)
- tricky hyparamers tuning (epochs, learning rate)
- repeat experiment
- borrow numbers from exiting papers