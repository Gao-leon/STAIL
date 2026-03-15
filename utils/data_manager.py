import logging
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from .data import get_dataset_definition, GenericDataset 

class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, increment):
        self.dataset_name = dataset_name
        
        self.definition = get_dataset_definition(dataset_name)
        
        self._setup_data(shuffle, seed)
        self._increments = increment

    @property
    def total_classes(self):
        return self._num_class
        
    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        return self._increments[task]

    def _setup_data(self, shuffle, seed):
        train_path = self.definition.files['train']
        val_path = self.definition.files['val']
        test_path = self.definition.files['test']
        
        self._train_data, self._num_class = self._read_text_and_group(train_path)
        self._val_data, _ = self._read_text_and_group(val_path)
        self._test_data, _ = self._read_text_and_group(test_path)

        self._train_trsf, self._test_trsf = self.definition.get_transforms()

        if hasattr(self.definition, 'class_order') and self.definition.class_order is not None:
            manual_order = self.definition.class_order
            if len(manual_order) != self._num_class:
                raise ValueError(
                    f"错误：在 data.py 中手动定义的 class_order 长度 ({len(manual_order)}) "
                    f"与数据集实际类别数量 ({self._num_class}) 不符。"
                )
            if sorted(manual_order) != list(range(self._num_class)):
                raise ValueError(
                    f"错误：手动定义的 class_order 必须包含 0 到 {self._num_class - 1} 的所有整数，且不重复。"
                )
            self._class_order = np.array(manual_order)
            logging.info(f"Class order: {self._class_order}")
        else:
            order = list(range(self._num_class))
            if shuffle:
                np.random.seed(seed)
                order = np.random.permutation(len(order)).tolist()
            self._class_order = np.array(order)
            logging.info(f"Class order: {self._class_order}")
            
        

    def _read_text_and_group(self, file_path):

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                all_lines = f.readlines()
        except FileNotFoundError:
            logging.error(f"Data file not found at: {file_path}")
            raise
        
        label_idx = self.definition.columns['label']
        separator = self.definition.separator

        all_labels = []
       
        for line in all_lines:
            try:
                label = int(line.strip().split(separator)[label_idx])
                all_labels.append(label)
            except (IndexError, ValueError):
                
                logging.warning(f"Could not parse label from line: {line.strip()}")
                continue
        
        if not all_labels:
            logging.error(f"No valid labels found in {file_path}. Please check the file format and config.")
            return [], 0
        
        unique_labels = sorted(list(set(all_labels)))
        num_classes = len(unique_labels)
        label_map = {lbl: i for i, lbl in enumerate(unique_labels)}
        grouped_data = [[] for _ in range(num_classes)]
        for line in all_lines:
            try:
                label = int(line.strip().split(separator)[label_idx])
                if label in label_map:
                    grouped_data[label_map[label]].append(line)
            except:
                continue

        return grouped_data, num_classes

    def get_dataset(self, indices, source, mode, appendent=None, ret_data=False,ret_raw_lines=False, data_aug=False):
        if source == 'train':
            x = self._train_data
        elif source == 'val':
            x = self._val_data
        elif source == 'test':
            x = self._test_data
        else:
            raise ValueError(f"Unknown data source {source}.")

        trsf = self._train_trsf if mode == 'train' else self._test_trsf

        data_lines = []
        for idx in indices:
            class_id = self._class_order[idx]
            if class_id < len(x):
                data_lines.extend(x[class_id])
        
        if appendent is not None:
            data_lines.extend(list(appendent))
        if ret_raw_lines:
            return data_lines
        
        dataset = GenericDataset(data_lines, trsf, self.definition, data_aug=data_aug)
        dataset.class_mapping = self._class_order 
        
        if ret_data:
            return data_lines, dataset
        else:
            return dataset
        
    def get_dataset_with_split(self, indices, source, mode, appendent=None, val_samples_per_class=0):
        
        all_lines = []
        if source == 'train':
            x = self._train_data
        elif source == 'val':
            x = self._val_data
        elif source == 'test':
            x = self._test_data
        else:
            raise ValueError(f"Unknown data source {source}.")

        for idx in indices:
            class_id = self._class_order[idx]
            if class_id < len(x):
                all_lines.extend(x[class_id])
        
        if appendent is not None:
            all_lines.extend(list(appendent))

        if val_samples_per_class <= 0:
            logging.warning("val_samples_per_class is 0, returning empty validation set.")
            trsf = self._train_trsf if mode == 'train' else self._test_trsf
            train_dataset = GenericDataset(all_lines, trsf, self.definition)
            train_dataset.class_mapping = self._class_order
            
            val_dataset = GenericDataset([], trsf, self.definition)
            val_dataset.class_mapping = self._class_order
            return train_dataset, val_dataset

        lines_by_class = {}
        label_idx = self.definition.columns['label']
        separator = self.definition.separator
        
        for line in all_lines:
            try:
                original_label = int(line.strip().split(separator)[label_idx])
                
                incremental_label = self._class_order.tolist().index(original_label)
                if incremental_label not in lines_by_class:
                    lines_by_class[incremental_label] = []
                lines_by_class[incremental_label].append(line)
            except (ValueError, IndexError):
                logging.warning(f"Could not parse label from line while splitting: {line.strip()}")
                continue

        train_lines = []
        val_lines = []
        
        for _, cls_lines in lines_by_class.items():
            np.random.shuffle(cls_lines)
            
            if len(cls_lines) > val_samples_per_class:
                val_lines.extend(cls_lines[:val_samples_per_class])
                train_lines.extend(cls_lines[val_samples_per_class:])
            else:
                logging.warning(f"Class has {len(cls_lines)} samples, less than val_samples_per_class={val_samples_per_class}. All samples are used for training.")
                train_lines.extend(cls_lines)

        trsf = self._train_trsf if mode == 'train' else self._test_trsf
        
        train_dataset = GenericDataset(train_lines, trsf, self.definition)
        train_dataset.class_mapping = self._class_order
        
        val_dataset = GenericDataset(val_lines, trsf, self.definition)
        val_dataset.class_mapping = self._class_order
        
        logging.info(f"Dataset split: Total={len(all_lines)}, Train={len(train_dataset)}, Validation={len(val_dataset)}")
        
        return train_dataset, val_dataset
    

    def get_class_name_map(self):
        logging.info("Getting class name map directly from definition...")
        
        if not hasattr(self.definition, 'class_names') or not self.definition.class_names:
            raise NotImplementedError(f"Dataset definition '{self.definition.name}' does not have a 'class_names' attribute.")
        
        ordered_class_names = {}
        for i in range(self._num_class):
            original_label = self._class_order[i]
            if original_label in self.definition.class_names:
                ordered_class_names[i] = self.definition.class_names[original_label]
            else:
                 logging.warning(f"Name for original label {original_label} not found in definition.")
        
        return ordered_class_names