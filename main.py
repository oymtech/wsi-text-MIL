import os
import torch
import warnings
import numpy as np

from dataloader import MIL_dataset, save_kfold_indices, load_kfold_data, create_data_loaders 
from utils.utils import seed_everything, EarlyStopping
from utils.model_config import load_model_config, get_model_class
from train import train_epoch, prediction, get_best_weight, train_distill_epoch
from data_adapter import build_adaptor, DatasetWithAdaptor
# from models.layers.prompt_text import PromptPredictionWrapper

warnings.filterwarnings('ignore')
gpu = 0 
device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def train(model, cancer, loader, fold, cfg):
    train_loader, val_loader, test_loader = loader
    optimizer = torch.optim.Adam(model.parameters(), lr = cfg['training']['lr'], weight_decay = 5e-4)

    early_stop = EarlyStopping(
        warmup=cfg['training']['warmup'],
        patience=cfg['training']['patience'],
        start_epoch=cfg['training']['start_epoch'],
        verbose=cfg['training']['verbose']
    )

    for epoch in range(cfg['training']['epoch']):

        print(f"Fold{fold} Epoch {epoch+1}/{cfg['training']['epoch']}, ")

        # train_epoch(model, optimizer, train_loader, cfg['model']['loss'], device)
        if cfg['model'].get('distill', False):
            train_distill_epoch(model, optimizer, train_loader, cfg['model']['loss'], device)
        else:
            train_epoch(model, optimizer, train_loader, cfg['model']['loss'], device)

        val_ci = prediction(model, val_loader, cfg['model']['loss'], device)

        early_stop(epoch, -val_ci)

        if early_stop.save_ckpt():
            print(f'Validation loss decreased ({early_stop.val_loss_min:.6f} --> {-val_ci:.6f}).  Saving model ...')
            if cfg['training']['save_model']:
                torch.save(model.state_dict(), f"saved_models/{cancer}/{cfg['model']['name']}/{fold}_{epoch}.pth")

        if epoch % 5 == 0 and epoch != 0:
            if cfg['training']['save_model']:
                torch.save(model.state_dict(), f"saved_models/{cancer}/{cfg['model']['name']}/{fold}_{epoch}.pth")
        if early_stop.stop(): 
            break

        test_id = prediction(model, test_loader, cfg['model']['loss'], device)

        print(f"Validation c-index: {val_ci:.4f}\n Test c-index: {test_id:.4f}")


if __name__ == '__main__':
    # Set random seed for reproducibility 
    seed_everything(42) 

    model_name = 'PatchCaptionGuided' 

    isTraining = True 

    config = load_model_config(model_name)
    print(f"Using model: {model_name} with configuration: {config}")
    model_class =  get_model_class(model_name)

    cancer = 'LIHC'
    dataset = MIL_dataset(cancer, config)
    adapter = build_adaptor(config) 
    dataset = DatasetWithAdaptor(dataset, adapter) 

    splits = save_kfold_indices(dataset, config['training']['fold'])

    testci = []
    index_num = 1

    for fold in range(config['training']['fold']):
        train_data, val_data, test_data = load_kfold_data(dataset, splits, fold)
        train_loader, val_loader, test_loader = create_data_loaders(train_data, val_data, test_data,batch_size=config['training']['batch_size'])
        print(f"Training on fold {fold+1}/{config['training']['fold']} with {len(train_loader)} training samples and {len(test_loader)} test samples")

        model = model_class(config['model']).to(device)
        # if config['model']['loss'] != 'nll':
        #     model = PromptPredictionWrapper(model, config['model']).to(device)

        # if fold != 4:
        #     continue

        test_ci = None

        if isTraining:
            train(model, cancer, (train_loader, val_loader,test_loader), fold=fold, cfg=config)
        else:
            _, test_ci = get_best_weight(model, f"saved_models/{cancer}/{config['model']['name']}", fold, test_loader, config['model']['loss'], device)

            testci.append(test_ci)

    if len(testci) > 0:
        print('--------------')
        print(config)
        print(f"Model {config['model']['name']} c-index: {testci}")
        print(np.mean(testci))
