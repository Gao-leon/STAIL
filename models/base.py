import copy
import logging
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.toolkit import tensor2numpy, accuracy
from scipy.spatial.distance import cdist
from scipy.special import softmax
import os
from sklearn.metrics import roc_auc_score
import random
from utils.data import get_dataset_definition
from PIL import Image
from torch.utils.data import Dataset, Subset
import inspect
EPSILON = 1e-8
batch_size = 64

class InMemoryDataset(Dataset):
    def __init__(self, pil_images, labels, transform=None):
        self.pil_images = pil_images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.pil_images)

    def __getitem__(self, index):
        img = self.pil_images[index]
        label = self.labels[index]
        if self.transform:
            img = self.transform(img)
        return img, label
    
class BaseLearner(object):
    def __init__(self, args):
        self.args = args
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network = None
        self._old_network = None
        self._data_memory, self._targets_memory = np.array([]), np.array([])
        self._image_memory_pil = []
        self._text_memory = []
        self._extra_text_memory = []
        self._extra_text_targets_memory = [] 
        self._task_class_ranges = []
        self.definition = get_dataset_definition(args['dataset'])
        self.text_memory_per_class = args.get("text_memory_per_class", None)
        self.text_selection_strategy = args.get("text_selection_strategy", "random")  #random #entropy #herding
        self.topk = 5

        self._memory_size = args["memory_size"]
        self._memory_per_class = args.get("memory_per_class", None)
        self._fixed_memory = args.get("fixed_memory", False)
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]
        self._final_total_classes = 0
        self._semantic_prototypes = None

        self._results_accuracy = []
        self._results_auc = []
        self._random_results_acc = []
        self._random_results_auc = []
        self._forward_transfer_results_acc = []
        self._forward_transfer_results_auc = []
        

    @property
    def exemplar_size(self):
        assert len(self._data_memory) == len(
            self._targets_memory
        ), "Exemplar size error."
        return len(self._targets_memory)

    @property
    def samples_per_class(self):
        if self._fixed_memory:
            return self._memory_per_class
        else:
            assert self._total_classes != 0, "Total classes is 0"
            return self._memory_size // self._total_classes

    @property
    def feature_dim(self):
        if isinstance(self._network, nn.DataParallel):
            return self._network.module.feature_dim
        else:
            return self._network.feature_dim
        # return self._network.feature_dim
    def _pil_loader(self, path):
        """
        用于从给定的文件路径加载图像。
        """
        try:
            with open(path, "rb") as f:
                img = Image.open(f)
                return img.convert("RGB")
        except FileNotFoundError:
            logging.error(f"Image file not found at: {path}")
            return Image.new('RGB', (224, 224), (0, 0, 0))

    def build_rehearsal_memory(self, data_manager, per_class):
        if self._fixed_memory:
            self._construct_exemplar_unified(data_manager, per_class)
        else:
            self._reduce_exemplar(data_manager, per_class)
            self._construct_exemplar(data_manager, per_class)
        
        if self.text_memory_per_class is not None and self.text_memory_per_class > per_class:
            num_extra_texts = self.text_memory_per_class - per_class
            self._construct_extra_text_exemplars(data_manager, num_extra_texts)
        
        self._preload_memory_buffer()

    def _preload_memory_buffer(self):
        
        logging.info(f"Pre-loading {len(self._data_memory)} exemplar images into RAM...")
        self._image_memory_pil = []
        for raw_line in self._data_memory:
            parts = raw_line.strip().split(self.definition.separator)
            path = self.definition.build_image_path(parts)
            self._image_memory_pil.append(self._pil_loader(path))
        logging.info("Pre-loading complete.")

        
    def save_checkpoint(self, filename):
        # self._network.cpu()
        save_dict = {
            "tasks": self._cur_task,
            "model_state_dict": self._network.state_dict(),
        }
        torch.save(save_dict, "{}_{}.pkl".format(filename, self._cur_task))

    def after_task(self):
        pass

    def _evaluate(self, y_pred, y_true):
        ret = {}
        y_true=y_true.reshape(-1)
        grouped = accuracy(y_pred.T[0], y_true, self._known_classes)
        ret["grouped"] = grouped
        ret["top1"] = grouped["total"]
        k_value = y_pred.shape[1] 
        ret["top{}".format(self.topk)] = np.around(
            (y_pred.T == np.tile(y_true, (k_value, 1))).sum() * 100 / len(y_true),
            decimals=2,
        )

        return ret

    def _calculate_ovr_auc(self, y_pred_probs, y_true, class_range):
        try:
            start_class, end_class = class_range
            task_pred_probs = y_pred_probs[:, start_class:end_class]
            y_true_remapped = y_true - start_class
            num_task_classes = task_pred_probs.shape[1]

            if num_task_classes > 1:
                per_class_auc = []
                for class_idx in range(num_task_classes):
                    y_true_binary = (y_true_remapped == class_idx).astype(int)
                    if len(np.unique(y_true_binary)) > 1:
                        y_score_for_class = task_pred_probs[:, class_idx]
                        per_class_auc.append(roc_auc_score(y_true_binary, y_score_for_class))
                    else:
                        per_class_auc.append(0.5) 
                return np.mean(per_class_auc) * 100.0
            elif num_task_classes == 1:
                return 50.0 
            else:
                return 0.0
        except ValueError as e:
            logging.warning(f"AUC calculation failed: {e}")
            return -1.0
    
    def _calculate_acc_metric(self, results):
        final_accs = results[-1]
        acc = np.mean(final_accs)
        return acc

    def _calculate_aaa_metric(self, results):
        all_task_points_acc = []
        for i in range(len(results)):
            current_avg_acc = np.mean(results[i])
            all_task_points_acc.append(current_avg_acc)
        
        aaa = np.mean(all_task_points_acc)
        return aaa

    def _calculate_bwt_metric(self, results):
        n_tasks = len(results)
        if n_tasks < 2:
            return 0.0

        bwt = 0.0
        for i in range(n_tasks - 1):
            acc_after_all = results[n_tasks - 1][i]
            acc_at_time_i = results[i][i]
            bwt += (acc_after_all - acc_at_time_i)
        
        return bwt / (n_tasks - 1)

    def eval_task(self, data_manager):
        cnn_accuracies, cnn_aucs = self._perform_evaluation_on_tasks(data_manager)
        self._results_accuracy.append(cnn_accuracies)
        self._results_auc.append(cnn_aucs)

        cnn_metrics = self._report_all_metrics(
            self._results_accuracy, self._results_auc, "cnn"
        )
        
        return cnn_metrics, None, None
    
    def _perform_evaluation_on_tasks(self, data_manager):
        logging.info("Performing evaluation on all seen tasks...")
        accuracies, aucs = [], []
        for i in range(self._cur_task + 1):
            task_range = self._task_class_ranges[i]
            task_dataset = data_manager.get_dataset(np.arange(*task_range), source='test', mode='test')
            task_loader = DataLoader(task_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

            (y_pred, y_true_acc), (y_probs, y_true_auc) = self._eval_cnn(task_loader), self._eval_cnn_auc(task_loader)
            y_pred_acc = y_pred[:, 0]
            
            task_accuracy = 100.0 * (y_pred_acc == y_true_acc).sum() / len(y_true_acc) if len(y_true_acc) > 0 else 0
            task_auc = self._calculate_ovr_auc(y_probs, y_true_auc, task_range)

            accuracies.append(task_accuracy)
            aucs.append(task_auc)
            logging.info(f"  - On Task {i} => Acc: {task_accuracy:.2f}%, AUC: {task_auc:.2f}%")
        
        return accuracies, aucs
    
    def _report_all_metrics(self, acc_matrix, auc_matrix, suffix):
        if not acc_matrix or not acc_matrix[-1]:
            return None
        metrics = {}
        logging.info(f"--- Final Metrics for [{suffix.upper()}] Classifier ---")

        metrics[f'Acc_auc'] = self._calculate_acc_metric(auc_matrix)
        metrics[f'AAA_auc'] = self._calculate_aaa_metric(auc_matrix)
        metrics[f'BWT_auc'] = self._calculate_bwt_metric(auc_matrix)
        

        for key, value in metrics.items():
            logging.info(f"{key}_{suffix}: {value:.2f}%")
        
        return metrics


    def incremental_train(self):
        self._task_class_ranges.append((self._known_classes, self._total_classes))
        pass

    def _train(self):
        pass

    def _get_memory(self):
        if len(self._data_memory) == 0:
            return None
        else:
            # return (self._data_memory, self._targets_memory)
            return self._data_memory, self._text_memory, self._targets_memory
   
        
    def _get_memory_by_task(self, task_idx):
        
        if task_idx < 0 or task_idx >= len(self._task_class_ranges):
            logging.warning(f"请求的任务索引 {task_idx} 无效。")
            return None, None, None

        start_class, end_class = self._task_class_ranges[task_idx]
        
        indices = np.where(
            (self._targets_memory >= start_class) & (self._targets_memory < end_class)
        )[0]

        if len(indices) == 0:
            return None, None, None
        
        return self._data_memory[indices], self._targets_memory[indices]
    
    def _get_text_memory_by_task(self, task_idx):
        _, paired_labels = self._get_memory_by_task(task_idx)
        
        paired_texts = []
        if paired_labels is not None:
            
            start_class, end_class = self._task_class_ranges[task_idx]
            paired_indices = np.where(
                (self._targets_memory >= start_class) & (self._targets_memory < end_class)
            )[0]
            paired_texts = [self._text_memory[i] for i in paired_indices]
        else:
            paired_labels = np.array([])
       
        if task_idx < len(self._extra_text_memory):
            extra_texts = self._extra_text_memory[task_idx]
            extra_labels = self._extra_text_targets_memory[task_idx]
        else:
            extra_texts, extra_labels = [], np.array([])

        all_texts = paired_texts + extra_texts
        all_labels = np.concatenate([paired_labels, extra_labels]) if len(paired_labels) > 0 or len(extra_labels) > 0 else np.array([])
        
        if len(all_texts) == 0:
            return None, None
            
        return all_texts, all_labels

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, _, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs)["logits"]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)

    def _eval_cnn(self, loader,model=None):
        if model is None:
            model = self._network
        
        original_mode = model.training
        model.eval()
        y_pred, y_true = [], []
        try:
            with torch.no_grad():
                for _, (_, inputs, _, targets) in enumerate(loader):
                    inputs = inputs.to(self._device)
                    
                    outputs = model(inputs)["logits"]
                    num_classes = outputs.shape[1]
                    k_value = min(self.topk, num_classes)
                    predicts = torch.topk(
                    outputs, k=k_value, dim=1, largest=True, sorted=True)[1]  # [bs, topk]
                    y_pred.append(predicts.cpu().numpy())
                    y_true.append(targets.cpu().numpy())
        finally:
            model.train(original_mode)
        return np.concatenate(y_pred), np.concatenate(y_true)  # [N, topk]
    
    def _eval_cnn_auc(self, loader, model=None):
       
        if model is None: model = self._network
        original_mode = model.training
        model.eval()
        y_pred_probs, y_true_batches = [], []
        try:
            with torch.no_grad():
                for _, (_, inputs, _, targets) in enumerate(loader):
                    inputs = inputs.to(self._device)
                    outputs = model(inputs)["logits"]
                    probs = torch.softmax(outputs, dim=1)
                    y_pred_probs.append(probs.cpu().numpy())
                    y_true_batches.append(targets.cpu().numpy())
        finally:
            model.train(original_mode)
        
        y_pred_probs_cat = np.concatenate(y_pred_probs)
        y_true_cat = np.concatenate(y_true_batches)
        
        if y_true_cat.ndim == 2:
            y_true_final = np.argmax(y_true_cat, axis=1)
        else:
            y_true_final = y_true_cat
        return y_pred_probs_cat, y_true_final
    

    def _eval_nme(self, loader, class_means):
        self._network.eval()
        vectors, y_true = self._extract_vectors(loader)
        vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T

        dists = cdist(class_means, vectors, "sqeuclidean")  # [nb_classes, N]
        scores = dists.T  

        return np.argsort(scores, axis=1)[:, : self.topk], y_true  # [N, topk]

    def _extract_vectors(self, loader):
        self._network.eval()
        vectors, targets = [], []
        for _, _inputs,_, _targets in loader:
            _targets = _targets.numpy()
            if isinstance(self._network, nn.DataParallel):
                _vectors = tensor2numpy(
                    self._network.module.extract_vector(_inputs.to(self._device))
                )
            else:
                _vectors = tensor2numpy(
                    self._network.extract_vector(_inputs.to(self._device))
                )
            # _vectors = tensor2numpy(
            #         self._network.extract_vector(_inputs.to(self._device))
            #     )

            vectors.append(_vectors)
            targets.append(_targets)

        return np.concatenate(vectors), np.concatenate(targets)

    def _reduce_exemplar(self, data_manager, m):
        logging.info("Reducing exemplars...({} per classes)".format(m))
        dummy_data, dummy_targets = copy.deepcopy(self._data_memory), copy.deepcopy(
            self._targets_memory
        )

        dummy_texts = copy.deepcopy(self._text_memory)

        self._class_means = np.zeros((self._total_classes, self.feature_dim))
        self._data_memory, self._targets_memory = np.array([]), np.array([])
        self._text_memory = []

        for class_idx in range(self._known_classes):
            mask = np.where(dummy_targets == class_idx)[0]
            dd, dt = dummy_data[mask][:m], dummy_targets[mask][:m]
            d_text = [dummy_texts[i] for i in mask][:m]
            self._data_memory = (
                np.concatenate((self._data_memory, dd))
                if len(self._data_memory) != 0
                else dd
            )
            self._targets_memory = (
                np.concatenate((self._targets_memory, dt))
                if len(self._targets_memory) != 0
                else dt
            )
            
            self._text_memory.extend(d_text)

            # Exemplar mean
            idx_dataset = data_manager.get_dataset(
                [], source="train", mode="test", appendent=dd
            )
            idx_loader = DataLoader(
                idx_dataset, batch_size=batch_size, shuffle=False, num_workers=4
            )
            vectors, _ = self._extract_vectors(idx_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            mean = np.mean(vectors, axis=0)
            mean = mean / np.linalg.norm(mean)

            self._class_means[class_idx, :] = mean

    def _construct_exemplar(self, data_manager, m): 
        logging.info("Constructing exemplars...({} per classes)".format(m))
        separator = self.definition.separator
        text_idx = self.definition.columns['text']

        for class_idx in range(self._known_classes, self._total_classes):
            data, idx_dataset = data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )
            idx_loader = DataLoader(
                idx_dataset, batch_size=batch_size, shuffle=False, num_workers=4
            )
            vectors, _ = self._extract_vectors(idx_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            class_mean = np.mean(vectors, axis=0)

            # Select
            selected_exemplars = []
            exemplar_vectors = []  # [n, feature_dim]
            selected_texts = []

            num_to_select = min(m, len(data))
            if num_to_select < m:
                logging.warning(f"Class {class_idx} has only {num_to_select} samples, less than the required {m}. Selecting all available samples.")
  
            for k in range(1, num_to_select + 1):
                S = np.sum(
                    exemplar_vectors, axis=0
                )  # [feature_dim] sum of selected exemplars vectors
                mu_p = (vectors + S) / k  # [n, feature_dim] sum to all vectors
                i = np.argmin(np.sqrt(np.sum((class_mean - mu_p) ** 2, axis=1)))
                selected_exemplars.append(data[i])  # New object to avoid passing by inference
                exemplar_vectors.append(
                    np.array(vectors[i])
                )  # New object to avoid passing by inference

                text = data[i].strip().split(separator)[text_idx]
                selected_texts.append(text)

                vectors = np.delete(
                    vectors, i, axis=0
                )  
                data = np.delete(
                    data, i, axis=0
                )  

            selected_exemplars = np.array(selected_exemplars)
            # exemplar_targets = np.full(m, class_idx)
            exemplar_targets = np.full(num_to_select, class_idx)
            self._data_memory = (
                np.concatenate((self._data_memory, selected_exemplars))
                if len(self._data_memory) != 0
                else selected_exemplars
            )
            self._targets_memory = (
                np.concatenate((self._targets_memory, exemplar_targets))
                if len(self._targets_memory) != 0
                else exemplar_targets
            )
            
            self._text_memory.extend(selected_texts)

            # Exemplar mean
            idx_dataset = data_manager.get_dataset(
                [],
                source="train",
                mode="test",
                appendent=selected_exemplars,
            )
            idx_loader = DataLoader(
                idx_dataset, batch_size=batch_size, shuffle=False, num_workers=4
            )
            vectors, _ = self._extract_vectors(idx_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            mean = np.mean(vectors, axis=0)
            mean = mean / np.linalg.norm(mean)

            self._class_means[class_idx, :] = mean

    def _construct_exemplar_unified(self, data_manager, m): 
        logging.info(
            "Constructing exemplars for new classes...({} per classes)".format(m)
        )
        _class_means = np.zeros((self._total_classes, self.feature_dim))
        separator = self.definition.separator
        text_idx = self.definition.columns['text']

        # Calculate the means of old classes with newly trained network
        for class_idx in range(self._known_classes):
            mask = np.where(self._targets_memory == class_idx)[0]
            class_data, class_targets = (
                self._data_memory[mask],
                self._targets_memory[mask],
            )

            class_dset = data_manager.get_dataset(
                [], source="train", mode="test", appendent=class_data
            )
            class_loader = DataLoader(
                class_dset, batch_size=batch_size, shuffle=False, num_workers=4
            )
            vectors, _ = self._extract_vectors(class_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            mean = np.mean(vectors, axis=0)
            mean = mean / np.linalg.norm(mean)

            _class_means[class_idx, :] = mean

        # Construct exemplars for new classes and calculate the means
        for class_idx in range(self._known_classes, self._total_classes):
            data,  class_dset = data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )
            class_loader = DataLoader(
                class_dset, batch_size=batch_size, shuffle=False, num_workers=4
            )

            vectors, _ = self._extract_vectors(class_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            class_mean = np.mean(vectors, axis=0)

            # Select
            selected_exemplars = []
            exemplar_vectors = []
            selected_texts = []

            num_to_select = min(m, len(data))
            if num_to_select < m:
                logging.warning(f"Class {class_idx} has only {num_to_select} samples, less than the required {m}. Selecting all available samples.")
  
            for k in range(1, num_to_select + 1):
                S = np.sum(
                    exemplar_vectors, axis=0
                )  # [feature_dim] sum of selected exemplars vectors
                mu_p = (vectors + S) / k  # [n, feature_dim] sum to all vectors
                i = np.argmin(np.sqrt(np.sum((class_mean - mu_p) ** 2, axis=1)))

                selected_exemplars.append(data[i]) 
                exemplar_vectors.append(
                    np.array(vectors[i])
                )  
                text = data[i].strip().split(separator)[text_idx]
                selected_texts.append(text)

                vectors = np.delete(
                    vectors, i, axis=0
                )  
                data = np.delete(
                    data, i, axis=0
                )  

            selected_exemplars = np.array(selected_exemplars)
            # exemplar_targets = np.full(m, class_idx)
            exemplar_targets = np.full(num_to_select, class_idx)
            self._data_memory = (
                np.concatenate((self._data_memory, selected_exemplars))
                if len(self._data_memory) != 0
                else selected_exemplars
            )
            self._targets_memory = (
                np.concatenate((self._targets_memory, exemplar_targets))
                if len(self._targets_memory) != 0
                else exemplar_targets
            )
            
            self._text_memory.extend(selected_texts)

            exemplar_dset = data_manager.get_dataset(
                [],
                source="train",
                mode="test",
                appendent=selected_exemplars
            )
            exemplar_loader = DataLoader(
                exemplar_dset, batch_size=batch_size, shuffle=False, num_workers=4
            )
            vectors, _ = self._extract_vectors(exemplar_loader)
            vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T
            mean = np.mean(vectors, axis=0)
            mean = mean / np.linalg.norm(mean)

            _class_means[class_idx, :] = mean

        self._class_means = _class_means

    def _construct_extra_text_exemplars(self, data_manager, num_extra_texts):
        logging.info(f"Constructing {num_extra_texts} extra text exemplars per class using '{self.text_selection_strategy}' strategy...")
        separator = self.definition.separator
        text_idx = self.definition.columns['text']
        label_idx = self.definition.columns['label']
        
        for class_idx in range(self._known_classes, self._total_classes):
            
            all_class_data, _ = data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )

            image_exemplars_for_this_class = self._data_memory[self._targets_memory == class_idx]
            image_exemplars_set = set(image_exemplars_for_this_class)

            all_texts = []
            candidate_indices = []
            
            for idx, line in enumerate(all_class_data):
                parts = line.strip().split(separator)
                text = parts[text_idx]
                all_texts.append(text)
                
                if line not in image_exemplars_set:
                    candidate_indices.append(idx)
            
            if len(candidate_indices) < num_extra_texts:
                logging.warning(f"Class {class_idx}: Only {len(candidate_indices)} samples left (required {num_extra_texts}). Selecting all.")
                num_to_sample = len(candidate_indices)
            else:
                num_to_sample = num_extra_texts
            
            if num_to_sample == 0:
                continue

            if self.text_selection_strategy == 'random':
                selected_indices = random.sample(candidate_indices, num_to_sample)
            else:
                logging.info(f"Class {class_idx}: Running {self.text_selection_strategy} selection...")
                selected_indices = self._select_indices_by_strategy(
                    all_texts, 
                    candidate_indices, 
                    num_to_sample, 
                    strategy=self.text_selection_strategy
                )
            
           
            selected_pure_texts = []
            selected_pure_labels = []
            
            for idx in selected_indices:
                
                line = all_class_data[idx]
                parts = line.strip().split(separator)
                text = parts[text_idx]
                label = int(parts[label_idx])
                
                selected_pure_texts.append(text)
                selected_pure_labels.append(label)

            self._extra_text_memory.append(selected_pure_texts)
            self._extra_text_targets_memory.append(np.array(selected_pure_labels))
            
            



    def _extract_text_features_from_llm(self, texts):
        
        net = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        
        
        if not hasattr(net, 'llm') or not hasattr(net, 'tokenizer'):
            logging.warning("Network does not have 'llm' or 'tokenizer'. Cannot perform text selection.")
            return None

        tokenizer = net.tokenizer
        llm = net.llm
        device = self._device
        
        inference_batch_size = 16 
        
        all_features = []
        
        original_mode = llm.training
        llm.eval()

        try:
            with torch.no_grad():
                for i in range(0, len(texts), inference_batch_size):
                    batch_texts = texts[i : i + inference_batch_size]
                    
                    # Tokenize
                    inputs = tokenizer(
                        batch_texts, 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True, 
                        max_length=128 
                    ).to(device)
                    
                    # Forward
                    outputs = llm(**inputs)
                    last_hidden = outputs.last_hidden_state
                    
                    
                    mask = inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).float()
                    sum_hidden = (last_hidden * mask).sum(1)
                    sum_mask = mask.sum(1).clamp(min=1e-9)
                    batch_features = sum_hidden / sum_mask
                    
                    batch_features = F.normalize(batch_features, p=2, dim=1)
                    
                    all_features.append(batch_features.cpu().numpy())
        finally:
            llm.train(original_mode)
        
        if len(all_features) == 0:
            return None
            
        return np.concatenate(all_features, axis=0)   

    def _select_indices_by_strategy(self, all_texts, candidate_indices, k, strategy='herding'):
        all_features = self._extract_text_features_from_llm(all_texts)
        
        if all_features is None:
            return random.sample(candidate_indices, k)
        
        class_mean = np.mean(all_features, axis=0)
        class_mean = class_mean / np.linalg.norm(class_mean)
        
        candidate_indices = np.array(candidate_indices)
        candidate_features = all_features[candidate_indices]
        
        selected_indices_local = [] 
        
        if strategy == 'herding':
           
            exemplar_sum = np.zeros_like(class_mean)
            mask = np.ones(len(candidate_indices), dtype=bool)
            
            for i in range(k):
                remaining_local_indices = np.where(mask)[0]
                if len(remaining_local_indices) == 0: break
                
                remaining_features = candidate_features[remaining_local_indices]
                
                
                target = (i + 1) * class_mean - exemplar_sum
                
                dists = np.linalg.norm(remaining_features - target, axis=1)
                
                best_local_idx_in_remaining = np.argmin(dists)
                best_local_idx = remaining_local_indices[best_local_idx_in_remaining]
                
                selected_indices_local.append(best_local_idx)
                exemplar_sum += candidate_features[best_local_idx]
                mask[best_local_idx] = False

        elif strategy == 'entropy':
            
            dists = np.linalg.norm(candidate_features - class_mean, axis=1)
            
            
            sorted_local_indices = np.argsort(dists)[::-1]
            selected_indices_local = sorted_local_indices[:k].tolist()
        
        else:
            return random.sample(candidate_indices.tolist(), k)

        final_selected_indices = candidate_indices[selected_indices_local]
        return final_selected_indices.tolist()