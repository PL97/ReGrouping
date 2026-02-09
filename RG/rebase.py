import pandas as pd
from pathlib import Path
import argparse

def rebase_paths(csv_file, output_file=None):
    df = pd.read_csv(csv_file)
    
    if 'path' not in df.columns:
        raise ValueError("CSV must contain a 'path' column.")

    df['path'] = df['path'].apply(lambda p: p.replace("/scratch.global/trava029/nih_cxr/", "/scratch.global/peng0347/NIHLT/"))

    if output_file:
        df.to_csv(output_file, index=False)
    else:
        df.to_csv(csv_file, index=False)

if __name__ == "__main__":
    rebase_paths("nihlt_train.csv", "nihlt_train_new.csv")