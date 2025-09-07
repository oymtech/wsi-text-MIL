import random
import numpy as np
import torch
import subprocess
from io import StringIO
import csv

# Set the random seed for reproducibility.
def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

# choose which cuda to run on
def get_lowest_gpu():
    try:
        smi_output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
            encoding='utf-8'
        )
        
        f = StringIO(smi_output)
        reader = csv.reader(f, delimiter=',')
        
        lowest_memory = float('inf')
        lowest_util = float('inf')
        lowest_gpu = None
        
        for row in reader:
            index, memory_used, memory_total, util_gpu = row
            memory_used = float(memory_used.strip())
            memory_total = float(memory_total.strip())
            memory_rate = memory_used / memory_total
            util_gpu = float(util_gpu.strip().replace(' %', ''))/100  # 移除百分号并转换为float
            
            if memory_rate + util_gpu < lowest_memory + lowest_util: 
                lowest_memory = memory_rate 
                lowest_util = util_gpu
                lowest_gpu = index.strip()
                
        return int(lowest_gpu)
    except Exception as e:
        print(f"Error: {e}")
        return None