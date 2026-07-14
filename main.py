import os
import re
import torch
import warnings
import numpy as np
import argparse
from dataloader import MIL_dataset, save_kfold_indices, load_kfold_data, create_data_loaders 
from utils.utils import seed_everything, EarlyStopping
from utils.model_config import load_model_config, get_model_class
from train import train_epoch, prediction, train_distill_epoch
from data_adapter import build_adaptor, DatasetWithAdaptor

warnings.filterwarnings('ignore')

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def train(model, cancer, loader, fold, cfg, device):
    train_loader, val_loader, test_loader = loader
    optimizer = torch.optim.Adam(model.parameters(), lr = cfg['training']['lr'], weight_decay = 5e-4)

    # Get early stopping monitor type from config (default: 'c_index')
    monitor = cfg['training'].get('early_stop_monitor', 'c_index')
    
    early_stop = EarlyStopping(
        warmup=cfg['training']['warmup'],
        patience=cfg['training']['patience'],
        start_epoch=cfg['training']['start_epoch'],
        verbose=cfg['training']['verbose'],
        monitor=monitor
    )

    choose_test_cid = 0

    for epoch in range(cfg['training']['epoch']):

        print(f"Fold{fold} Epoch {epoch+1}/{cfg['training']['epoch']}, ")

        # train_epoch(model, optimizer, train_loader, cfg['model']['loss'], device)
        train_cid = 0
        if cfg['model'].get('distill', False):
            train_cid = train_distill_epoch(model, optimizer, train_loader, cfg, device)
        else:
            train_cid = train_epoch(model, optimizer, train_loader, cfg, device)

        # Get validation metrics (loss and/or c_index)
        val_loss, val_ci = prediction(model, val_loader, cfg['model']['loss'], device, cfg)
        
        if monitor == 'loss' and val_loss is not None:
            early_stop_metric = val_loss
        else:
            early_stop_metric = val_ci

        train_cid_thres = cfg['training'].get('train_cid_thres', 0)
        early_stop(epoch, early_stop_metric, train_cid>train_cid_thres)

        test_id = prediction(model, test_loader, cfg['model']['loss'], device)

        if early_stop.save_ckpt():
            choose_test_cid = test_id
            if cfg['training']['save_model']:
                save_dir = f"saved_models/{cancer}/{cfg['model']['name']}"
                os.makedirs(save_dir, exist_ok=True)

                model_path = f"{save_dir}/{fold}.pth"
                torch.save(model.state_dict(), model_path)
                print(f"Model successfully saved to: {model_path}")
            

        if early_stop.stop(): 
            break

        # Print validation metrics
        if val_loss is not None:
            print(f"Validation loss: {val_loss:.4f}, Validation c-index: {val_ci:.4f}\n Test c-index: {test_id:.4f}")
        else:
            print(f"Validation c-index: {val_ci:.4f}\n Test c-index: {test_id:.4f}")
    
    return choose_test_cid 

if __name__ == '__main__':
    seed = 42
    seed_everything(seed) 

    # 创建参数解析器
    parser = argparse.ArgumentParser(description='Train MIL model with configurable parameters')
    
    # 添加命令行参数
    parser.add_argument('--gpu', type=int, default=6, 
                        help='GPU device index to use (default: 6)')
    parser.add_argument('--cancer', type=str, default='KIRC', 
                        help='Cancer type (default: KIRC)')
    parser.add_argument('--model_name', type=str, default='MambaMILv2', 
                        help='Model name to use (default: MambaMILv2)')
    parser.add_argument('--no-training', action='store_false', dest='training',
                    help='Whether to evaluate the model (default: train)')
    parser.add_argument('--dropout1', type=float, default=-1.0, 
                    help='dropout1 parameter for model (default: 0.0)')
    parser.add_argument('--l1_reg_weight', type=float, default=1e-5,
                    help='L1 regularization weight for model (default: 1e-5)')
    parser.add_argument('--config', type=str, default=None,
                    help='Path to custom config file (optional, overrides default config)')
    
    # 解析参数
    args = parser.parse_args()

    # 使用解析后的参数
    gpu = args.gpu
    cancer = args.cancer
    model_name = args.model_name
    isTraining = args.training
    dropout1 = args.dropout1 

    # 设置设备
    device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Training configuration - GPU: {gpu}, Cancer: {cancer}, Model: {model_name}")
    
    # 支持自定义配置文件：优先使用 --config 参数，其次使用 CUSTOM_CONFIG 环境变量
    if args.config is not None:
        config_path = args.config
        print(f"📄 Using custom config: {config_path}")
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    elif os.environ.get('CUSTOM_CONFIG') is not None:
        config_path = os.environ.get('CUSTOM_CONFIG')
        print(f"📄 Using custom config from env: {config_path}")
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # 默认加载方式
        config = load_model_config(cancer, model_name)
    
    if dropout1 > 0:
        config['model']['dropout1'] = dropout1
    config['training']['l1_reg_weight'] = args.l1_reg_weight 
    print(f"Using model: {model_name} with configuration: {config}")
    model_class =  get_model_class(model_name)

    dataset = MIL_dataset(cancer, config)
    adapter = build_adaptor(config) 
    dataset = DatasetWithAdaptor(dataset, adapter) 

    splits = save_kfold_indices(dataset, config['training']['fold'], seed=seed)

    test_cids = []

    for fold in range(config['training']['fold']):
        train_data, val_data, test_data = load_kfold_data(dataset, splits, fold)
        train_loader, val_loader, test_loader = create_data_loaders(train_data, val_data, test_data,batch_size=config['training']['batch_size'])
        print(f"Training on fold {fold+1}/{config['training']['fold']} with {len(train_loader)} training samples and {len(test_loader)} test samples")

        model = model_class(config['model']).to(device)

        test_ci = None

        if isTraining:
            test_ci = train(model, cancer, (train_loader, val_loader,test_loader), fold=fold, cfg=config, device=device)
        else:
            model.load_state_dict(torch.load(f"saved_models/{cancer}/{config['model']['name']}/{fold}.pth", map_location=device), strict=False)
            test_ci = prediction(model, test_loader, config['model']['loss'], device)

        test_cids.append(test_ci)

    if len(test_cids) > 0:
        print('--------------')
        print(config)
        formatted_cids = [f"{cid:.3f}" for cid in test_cids]
        print(f"Model {config['model']['name']} c-index: {formatted_cids}")
        print(f"Mean c-index: {np.mean(test_cids):.3f}")

