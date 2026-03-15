import logging
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import os
import ast

class BaseDatasetDefinition:
    name = "Base"
    root_dir = ""      
    files = {}          
    image_root = ""    
    separator = ""      
    columns = {}        
    normalization = {}  
    class_order = None

    def get_transforms(self):
        raise NotImplementedError("每个数据集定义都必须实现 get_transforms() 方法。")

    def build_image_path(self, data_parts):
        raise NotImplementedError("每个数据集定义都必须实现 build_image_path() 方法。")


class USData_Definition(BaseDatasetDefinition):
   
    def __init__(self):
        super().__init__()
        self.name = 'us-data'
        self.root_dir = ''
        self.files = {
            'train': f"{self.root_dir}/us-data-train.txt",
            'val': f"{self.root_dir}/us-data-val.txt",
            'test': f"{self.root_dir}/us-data-test.txt"
        }
        
        self.image_root = self.root_dir 
        
        self.separator = '[token]'

        self.columns = {
            'image_file': 0, 'patient_id': 1, 'dataset_part': 2, 'label': 3, 'text': 4
        }
        
        self.normalization = {
            'mean': [0.1501, 0.1515, 0.1570], 'std': [0.1974, 0.1984, 0.2024]
        }
        self.class_order = [
            13, 21, 18, 37, 25, 10, 26, 8, 24, 1, 
            17, 34, 0, 16, 2, 27, 30, 12, 6, 15, 
            20, 22, 35, 14, 36, 39, 23, 7, 28, 19, 
            11, 5, 32, 4, 9, 38, 31, 3, 29, 40, 33]

    def get_transforms(self):
        
        mean, std = self.normalization['mean'], self.normalization['std']
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return train_transform, test_transform

    def build_image_path(self, data_parts):
        dataset_part_raw = data_parts[self.columns['dataset_part']]  
        mapping = {
        'liver': 'Liver_report',
        'mammary': 'Mammary_report',
        'thyroid': 'Thyroid_report'
        }
        dataset_part = mapping[dataset_part_raw]
        img_file = data_parts[self.columns['image_file']]
        
        
        return f"{self.image_root}/{dataset_part}/{img_file}"

class MS_CXR_Definition(BaseDatasetDefinition):
    
    def __init__(self):
        super().__init__()
        self.name = 'ms-cxr'
        
        self.root_dir = ''
        
        self.image_root = ''
        
        self.files = {
            'train': f"{self.root_dir}/ms-cxr-train.txt",
            'val': f"{self.root_dir}/ms-cxr-val.txt",
            'test': f"{self.root_dir}/ms-cxr-test.txt"
        }
        
        self.separator = '[token]'
        
        
        self.columns = {
            'image_file': 0, 
            'class_name': 1,    
            'label': 2,         
            'text': 3           
        }
        
        
        self.normalization = {
            'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]
        }
        self.class_order = [0, 1, 2, 5, 6, 7, 3, 4]

    def get_transforms(self):
        mean, std = self.normalization['mean'], self.normalization['std']
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation((-45, 45)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return train_transform, test_transform


    def build_image_path(self, data_parts):
        
        relative_path = data_parts[self.columns['image_file']]
        return os.path.join(self.image_root, relative_path)
    
    
class ODIR_Definition(BaseDatasetDefinition):
    def __init__(self):
        super().__init__()
        self.name = 'ODIR-5K'
        
        self.root_dir = ''
        
        self.files = {
            'train': "",
            'val': "",
            'test': ""
        }
        self.image_root = self.root_dir 
        
        self.separator = '[token]'
        self.columns = {
            'image_file': 0, 
            'class_name': 1,    
            'label': 2,         
            'text': 3           
        }
       
        self.normalization = {
            'mean': [0.4370, 0.2807, 0.1534], 'std': [0.2895, 0.2086, 0.1456]
        }
        self.class_order = [2, 3, 0, 4, 5, 6, 7, 1]

    def get_transforms(self):
        mean, std = self.normalization['mean'], self.normalization['std']
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return train_transform, test_transform
    
    def build_image_path(self, data_parts):
    
        img_file = data_parts[self.columns['image_file']]
        return os.path.join(self.image_root, img_file)

    
def get_dataset_definition(dataset_name):
    if dataset_name == 'us-data':
        return USData_Definition()
    elif dataset_name == 'ms-cxr':
        return MS_CXR_Definition()
    elif dataset_name == 'ODIR-5K':
        return ODIR_Definition()
    else:
        raise ValueError(f"数据集 '{dataset_name}' 的定义未在 data.py 中找到。")


class GenericDataset(Dataset):
    def __init__(self, data_lines, transform, definition,data_aug=False):
        self.data_lines = data_lines
        self.transform = transform
        self.definition = definition
        self.class_mapping = None
        self.data_aug = data_aug

    def __len__(self):
        return len(self.data_lines)

    def __getitem__(self, idx):
        raw_line = self.data_lines[idx]
        parts = raw_line.strip().split(self.definition.separator)
        
        text = parts[self.definition.columns['text']]

        image_path = self.definition.build_image_path(parts)
        
        image = self._pil_loader(image_path)
        if 'label' in self.definition.columns:
            label = int(parts[self.definition.columns['label']])
        
        elif hasattr(self.definition, 'label_map'):
            class_name_str = parts[self.definition.columns['class_name']]
            
            class_list = ast.literal_eval(class_name_str)
            
            class_key = class_list[0]
            
            label = self.definition.label_map[class_key]
        
        else:
            raise ValueError(f"数据集 '{self.definition.name}' 的 'Definition' 既未定义 'label' 列也未提供 'label_map'。")
        
        
        if self.class_mapping is not None:
            final_label = np.where(self.class_mapping == label)[0][0]
        else:
            final_label = label
      
        if self.data_aug:
            image1 = self.transform(image)
            image2 = self.transform(image)
            if self.class_mapping is not None:
                final_label = np.where(self.class_mapping == label)[0][0]
            else:
                final_label = label
            return idx, image1, image2, text, final_label
        else:
            image = self.transform(image)
            if self.class_mapping is not None:
                final_label = np.where(self.class_mapping == label)[0][0]
            else:
                final_label = label
            return idx, image, text, final_label

    def _pil_loader(self, path):
        try:
            with open(path, "rb") as f:
                img = Image.open(f)
                return img.convert("RGB")
        except FileNotFoundError:
            logging.error(f"Image file not found at: {path}")
            return Image.new('RGB', (224, 224), (0, 0, 0))