import h5py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset, random_split 
from sklearn.model_selection import KFold

from dataclasses import dataclass
from typing import Union
import os

Tensor = torch.Tensor

# Save the split results of 5-fold cross-validation
def save_kfold_indices(dataset, fold, seed=42):
    kf = KFold(n_splits=fold, shuffle=True, random_state=seed)
    splits = list(kf.split(range(len(dataset))))
    return splits

# Load the k-fold data for training and validation 
# def load_kfold_data(dataset, splits, fold):
#     train_indices, val_indices = splits[fold]
#     train_data = Subset(dataset, train_indices)
#     val_data = Subset(dataset, val_indices)
#     return train_data, val_data
def load_kfold_data(dataset, splits, fold, val_ratio=0.2, seed=42):
    train_indices, test_indices = splits[fold]

    train_size = int(len(train_indices) * (1 - val_ratio))
    val_size = len(train_indices) - train_size
    # 固定 random_split 的种子
    gen = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(train_indices, [train_size, val_size], generator=gen)

    train_data = Subset(dataset, train_indices)
    val_data = Subset(dataset, val_indices)
    test_data = Subset(dataset, test_indices)

    return train_data, val_data, test_data

# Create data loaders for training and validation datasets 
# def create_data_loaders(train_data, val_data, batch_size):
#     num = 4
#     train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num)
#     val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num)
#     return train_loader, val_loader

# Create data loaders for training and validation datasets 
def create_data_loaders(train_data, val_data, test_data, batch_size, seed=42):
    num = int(os.environ.get('PATCHCAPTION_NUM_WORKERS', 4))
    # 固定 DataLoader 的 shuffle 种子
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, 
                               num_workers=num, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num)
    test_data = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num)
    return train_loader, val_loader, test_data

@dataclass
class MILSample:
    img: Union[Tensor, list[Tensor]]  # Image features, can be a list of tensors
    caption: Tensor 
    report: Tensor
    coords: Tensor
    time: Union[int, float, Tensor]
    time_bin: Union[int, Tensor]
    status: Union[int, Tensor]

    # def __post_init__(self):
    #     if isinstance(self.img, Tensor):
    #         self.img = [self.img]

    def __iter__(self):
        yield from (self.img, self.caption, self.report, self.coords, self.time, self.time_bin, self.status)    


class MIL_dataset(Dataset):
    def __init__(self, cancer, config):
        self.config = config

        # self.label = pd.read_csv(f'/mnt/ougy/WSI/{cancer}/label.csv')
        # img_path = f'/mnt/ougy/WSI/{cancer}/img/' 
        # report_path = '/mnt/ougy/ClinicalReport/GPTClean/{cancer}/feature2/' 

        data_root = config.get('data', {}).get(
            'root',
            os.environ.get('PATCHCAPTION_DATA_ROOT', '/workspace/data')
        )
        cancer_root = os.path.join(data_root, cancer)
        self.label = pd.read_csv(os.path.join(cancer_root, 'label_modality_map.csv'))
        img_path = os.path.join(cancer_root, 'img') + os.sep
        report_path = os.path.join(cancer_root, 'report') + os.sep
        self.report_dim = config.get('model', {}).get('report_input_dim', 512)

        self.imgs, self.captions, self.coords = self.__load_imgs(img_path, self.label['case_submitter_id'].values) 

        self.reports = self.__load_reports(report_path, self.label['case_submitter_id'].values) 

        self.survival_time_bins = self.__calculate_discrete_time_bin(config['model']['time_bins']) 

    def __len__(self):
        return len(self.label)
    
    def __load_label(self, idx):
       pid = self.label.iloc[idx]['case_submitter_id']
       time = self.label.iloc[idx]['days_to_last_follow_up']
       status = self.label.iloc[idx]['vital_status']
       return pid, time, status 

    def __load_imgs(self, path, ids):
        imgs = [] 
        captions = []
        coords = []
        for i in ids:
            img_path = path + f'{i}.h5'
            img = h5py.File(img_path, 'r')
            imgs.append(img['image_features'])
            captions.append(img['text_features'])
            coords.append(img['coords'])
        return imgs, captions, coords
    
    def __load_reports(self, path, ids):
        if not os.path.exists(path):
            return np.nan
        reports = []
        for i in ids:
            report_path = path + f'{i}.pt'
            report = torch.load(report_path)
            reports.append(report)
        return reports

    def __calculate_discrete_time_bin(self, bins=4):
        survival_times = self.label['days_to_last_follow_up'].values
        sorted_times = np.sort(survival_times)
        split_points_indices = [int(len(sorted_times) * p / bins) for p in range(1, bins)]
        split_points = sorted_times[split_points_indices]

        time_partition_idx_list = []
        for time in survival_times:
            for i in range(len(split_points)):
                if time < split_points[i]:
                    time_partition_idx_list.append(i)
                    break
            else:
                time_partition_idx_list.append(len(split_points))
        return time_partition_idx_list
    

    def __transform(self, data):
        if isinstance(data, list):
            data = [torch.tensor(item, dtype=torch.float32) for item in data]
        elif isinstance(data, torch.Tensor):
            data = data.detach().clone().float()
        else:
            data = torch.as_tensor(np.asarray(data), dtype=torch.float32)
        return data

    def __getitem__(self, idx):
        _, time, status = self.__load_label(idx)
        time_bin = self.survival_time_bins[idx]

        img = self.imgs[idx]
        caption = self.captions[idx]
        coords = self.coords[idx]
        report = self.reports[idx] if self.reports is not np.nan else torch.zeros(self.report_dim)

        data = self.__transform(img), self.__transform(caption), self.__transform(report), self.__transform(coords), time, time_bin, status

        sample = MILSample(*data)

        return sample 
