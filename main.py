import json
import argparse
import torch
import os
import sys
import atexit
import signal
from trainer import train
import random         
import numpy as np


os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ["TOKENIZERS_PARALLELISM"] = "false"


_reserved_tensors = []  

def release_memory(*args):
   
    global _reserved_tensors
    if _reserved_tensors:
        print("\n" + "="*40)
        print("正在触发显存清理机制...")
        _reserved_tensors.clear()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect() 
            
        print(">>> 预留的显存已释放 (Cache Emptied)。")
        print("="*40 + "\n")
    
    if args:
        sys.exit(0)

atexit.register(release_memory)

signal.signal(signal.SIGINT, release_memory)
signal.signal(signal.SIGTERM, release_memory)

def reserve_memory_safe():
    global _reserved_tensors
    
    reservations_gb = {
        0: 0.0, 
    }
    
    print(f"正在根据硬编码的环境变量进行显存预留... 计划: {reservations_gb}")

    if not torch.cuda.is_available():
        print("错误：CUDA不可用。")
        return

    try:
        for mapped_id, reserve_gb in reservations_gb.items():
            device = torch.device(f"cuda:{mapped_id}")
            bytes_to_reserve = int(reserve_gb * (1024**3))
            
            tensor = torch.empty(bytes_to_reserve // 4, dtype=torch.float32, device=device)
            _reserved_tensors.append(tensor)
            
            print(f"成功在 映射后GPU {mapped_id} ({torch.cuda.get_device_name(mapped_id)}) 上保留了 {reserve_gb:.2f} GB。")
    except RuntimeError as e:
        print(f"显存预留失败: {e}")
        release_memory()
        exit()


def main():
    
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args)
    args.update(param)
    reserve_memory_safe()

    try:
        args['device'] = list(range(len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))))
        
        train(args)
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("="*50)
            print("捕获到 CUDA Out of Memory 错误！程序已终止。")
            for i in range(torch.cuda.device_count()):
                try:
                    max_mem_gb = torch.cuda.max_memory_allocated(i) / (1024**3)
                    print(f"  --> 映射后GPU {i} 的峰值内存占用: {max_mem_gb:.2f} GB")
                except:
                    pass
            print("请根据以上峰值，更新 main.py 中的 reservations_gb 字典。")
            print("="*50)
        else:
            raise e
    except KeyboardInterrupt:
        print("\n用户手动中断 (KeyboardInterrupt)")
    finally:
        release_memory()

def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)
    return param
 
def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorithms.')
    parser.add_argument('--config', type=str, default='exps/replay.json',
                        help='Json file of settings.')
    return parser

if __name__ == '__main__': 
    main()