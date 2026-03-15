import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import numpy as np
import random
from torch.utils.tensorboard import SummaryWriter

def train(args):
    seed_list = copy.deepcopy(args["seed"])

    for seed in seed_list:
        args["seed"] = seed
        _train(args)


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    increment_val = args['increment']
    if isinstance(increment_val, list):
        increment_str = "_".join(map(str, increment_val))
    else:
        increment_str = str(increment_val)
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, increment_str)
    
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        increment_str,
        args.get("prefix", "exp"), 
        args["seed"],
        args["convnet_type"],
    )
    
    writer = SummaryWriter(log_dir=logfilename)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    # _set_random()
    _set_random(args["seed"])
    _set_device(args)
    print_args(args)
    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["increment"]
    )
    model = factory.get_model(args["model_name"], args)

    for task in range(data_manager.nb_tasks):
        logging.info("="*20 + f" Task {task} " + "="*20)
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager,writer)
        model.eval_task(data_manager)
        model.after_task()

    writer.close()


def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus

def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
