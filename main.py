import os
import json
import torch
import warnings
import numpy as np

from dataloader import MIL_dataset, save_kfold_indices, load_kfold_data, create_data_loaders 
from utils.utils import seed_everything
from utils.model_config import load_model_config, get_model_class
from train import train_epoch, prediction
from data_adapter import build_adaptor, DatasetWithAdaptor
from models.layers import CachedLearnablePromptEncoder


warnings.filterwarnings('ignore')
gpu = 2 
device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seed for reproducibility 
seed_everything(42)  

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def label_to_text(bins):
    path = 'configs/survival_prompts.json' 
    with open(path, 'r') as f:
        data = json.load(f)

    context = data['context_templates']
    classes = data['class_names']

    texts = [] 

    for b in range(bins):
        pre_context = context[0]
        survival_context = classes[str(b)][0]

        text = pre_context + survival_context

        texts.append(text)

    return texts

def train(model, trainloader, testloader, fold, config):
    optimizer = torch.optim.Adam(model.parameters(), lr = config['training']['lr'], weight_decay = 5e-4)

    best_cindex = 0.0
    for epoch in range(config['training']['epoch']):

        print(f"Fold{fold} Epoch {epoch+1}/{config['training']['epoch']}, ")

        train_epoch(model, optimizer, trainloader, config['model']['loss'], device)
        val_ci = prediction(model, testloader, config['model']['loss'], device)

        print(f"Validation c-index: {val_ci:.4f}")

        if val_ci > best_cindex:
            best_cindex = val_ci
            print(f"New best c-index: {best_cindex:.4f} at epoch {epoch}") 
            if config['training']['save_model']:
                torch.save(model.state_dict(), f"saved_models/{config['model']['name']}/{fold}.pth")
        
    print(f"Best c-index after training: {best_cindex:.4f}")

    return  best_cindex

if __name__ == '__main__':

    model_name = 'ReportMLP' 

    isTraining = True 

    config = load_model_config(model_name)
    print(f"Using model: {model_name} with configuration: {config}")
    model_class =  get_model_class(model_name)

    cancer = 'KIRC'
    dataset = MIL_dataset(cancer, config)
    adapter = build_adaptor(config) 
    dataset = DatasetWithAdaptor(dataset, adapter) 

    splits = save_kfold_indices(dataset, config['training']['fold'])

    testci = []
    index_num = 1

    text_encoder = None
    if config['model']['loss'] != 'nll':
       label_texts = label_to_text(config['model']['time_bins']) 
       text_encoder = CachedLearnablePromptEncoder(
                model_path= r"/mnt/ougy/OpenModelWeight/ClinicalBERT/",
                fixed_texts= label_texts,
                # num_prompt_tokens=2,
                num_prompt_tokens=int(config['model']['num_prompt_tokens']),
                prompt_position="front"
            )


    for fold in range(config['training']['fold']):
        train_data, test_data = load_kfold_data(dataset, splits, fold)
        train_loader, test_loader = create_data_loaders(train_data, test_data,batch_size=config['training']['batch_size'])
        print(f"Training on fold {fold+1}/{config['training']['fold']} with {len(train_loader)} training samples and {len(test_loader)} test samples")

        model = model_class(config['model'], text_encoder=text_encoder).to(device)

        test_ci = None

        if isTraining:
            test_ci = train(model, train_loader, test_loader, fold=fold, config=config)
        else:
            model.load_state_dict(torch.load(f"saved_models/{config['model']['name']}/{fold}.pth"))
            test_ci = prediction(model, test_loader, config['training']['loss'], device)

        testci.append(test_ci)

        fold += 1

    print('--------------')
    print(config)
    print(f"Model {config['model']['name']} c-index: {testci}")
    print(np.mean(testci))