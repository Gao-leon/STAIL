import logging
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset 
from models.base import BaseLearner, InMemoryDataset
from utils.inc_net import IncrementalNet
from utils.inc_net import CosineIncrementalNet
from utils.inc_net import LLMIncrementalNet
from utils.toolkit import target2onehot, tensor2numpy
from sklearn.metrics import roc_auc_score
import copy
EPSILON = 1e-8


init_epoch = 160
init_lr = 0.0001
init_milestones = [100 , 140]
init_lr_decay = 0.1
init_weight_decay = 0.0005


epochs = 120
lrate = 0.0001
milestones = [70 , 100]
lrate_decay = 0.1
batch_size = 64
text_batch_size = 128
weight_decay = 2e-4
num_workers = 8
T = 2


class iCaRLWithText(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = LLMIncrementalNet(args, False)

    def after_task(self):
        self._old_network = self._network.copy().freeze()
        self._known_classes = self._total_classes
        logging.info("Exemplar size: {}".format(self.exemplar_size))
        logging.info(f"Paired text memory size: {len(self._text_memory)}")
        logging.info(f"Extra text memory size: {[len(texts) for texts in self._extra_text_memory]}")

    def incremental_train(self, data_manager, writer):
        self.data_manager = data_manager 
      
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._task_class_ranges.append((self._known_classes, self._total_classes))
        
       
        self._network.update_fc(self._total_classes)
        self._network.add_cl_module()
        
        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        # memory_data = self._get_sample_records()
        memory_data = self._get_memory()
        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
            mode="train",
            
            appendent=memory_data[0] if memory_data is not None else None
        )
       
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

    
        # self._network.to(self._device)
        self._freeze_modules()

        self._train(self.train_loader, self.test_loader, writer)
        self.build_rehearsal_memory(data_manager, self.samples_per_class)
   

    def _train(self, train_loader, test_loader, writer):
        # self._network.to(self._device)
        if self._old_network is not None:
            # self._old_network.to(self._device)
            pass

        if self._cur_task == 0:
            optimizer=optim.Adam(self._network.parameters(),
                lr=init_lr,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=init_weight_decay,
                amsgrad=False)
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=init_milestones, gamma=init_lr_decay
            )
            self._init_train(train_loader, test_loader, optimizer, scheduler, writer)
        else:
            optimizer=optim.Adam(self._network.parameters(),
                lr=lrate,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=weight_decay,
                amsgrad=False)
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=milestones, gamma=lrate_decay
            )
            self._update_representation(train_loader, test_loader, optimizer, scheduler, writer)

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, writer):
        
        tokenizer = self._network.tokenizer
        prog_bar = tqdm(range(init_epoch))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, texts, targets) in enumerate(train_loader):
                
                inputs, targets = inputs.to(self._device), targets.to(self._device).view(-1) 
                tokenized = tokenizer(
                    list(texts), 
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                
                tokenized = {k: v.to(self._device) for k, v in tokenized.items()}
                
                outputs = self._network(inputs, tokenized['input_ids'], tokenized['attention_mask']) 
                logits = outputs["logits"]

                loss_baseline = F.cross_entropy(logits, targets)

                loss_multimodal = self._compute_multimodal_losses(outputs, targets)
                loss = loss_baseline + loss_multimodal

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            avg_loss = losses / len(train_loader)

            writer.add_scalar(f'Loss/train_task_{self._cur_task}', avg_loss, epoch)

            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                writer.add_scalar(f'Accuracy/test_task_{self._cur_task}', test_acc, epoch)
                info = (f"Task {self._cur_task}, Epoch {epoch + 1}/{init_epoch} => "
                        f"Loss {losses / len(train_loader):.3f}, Train_accy {train_acc:.2f}%, "
                        f"Test_accy {test_acc:.2f}%")

            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    init_epoch,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler, writer):
        
        tokenizer = self._network.tokenizer
        prog_bar = tqdm(range(epochs))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, texts, targets) in enumerate(train_loader):
                
                inputs, targets = inputs.to(self._device), targets.to(self._device).view(-1) 
                tokenized = tokenizer(
                    list(texts), 
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                ) 
                
                tokenized = {k: v.to(self._device) for k, v in tokenized.items()}
                
                outputs = self._network(inputs, tokenized['input_ids'], tokenized['attention_mask']) 
                logits = outputs["logits"]

                loss_clf = F.cross_entropy(logits, targets)
                self._old_network.to(self._device)
                
                
                with torch.no_grad():
                    old_logits = self._old_network(inputs)["logits"]
                
                self._old_network.to("cpu")
                torch.cuda.empty_cache()
                loss_kd = _KD_loss(
                    logits[:, : self._known_classes],
                    old_logits,
                    T,
                )

                loss_baseline = loss_clf + loss_kd
                
                loss_multimodal = self._compute_multimodal_losses(outputs, targets)
                
                loss = loss_baseline + loss_multimodal

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            avg_loss = losses / len(train_loader)
            writer.add_scalar(f'Loss/train_task_{self._cur_task}', avg_loss, epoch)

            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                writer.add_scalar(f'Accuracy/test_task_{self._cur_task}', test_acc, epoch)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)
        logging.info(info)
    def _compute_multimodal_losses(self, outputs, targets):
        
        image_features = outputs["image_features"]
        paired_text_features = outputs["text_features"] 
        paired_text_features = paired_text_features.to(image_features.device)
        total_multimodal_loss = torch.tensor(0.0, device=self._device)
        # tokenizer = self._network.module.tokenizer if isinstance(self._network, nn.DataParallel) else self._network.tokenizer
        tokenizer =  self._network.tokenizer
        
        loss_dsa = F.mse_loss(image_features, paired_text_features)
        total_multimodal_loss += self.args.get('DSA_loss_weight', 1.0) * loss_dsa
        
        current_task_mask = (targets >= self._known_classes)
        if torch.any(current_task_mask):
            
            img_feats_cur = image_features[current_task_mask]
            labels_cur = targets[current_task_mask]
        
            all_current_task_lines = self.data_manager.get_dataset(
                np.arange(self._known_classes, self._total_classes),
                source='train', mode='train', ret_raw_lines=True
            )
            sampled_lines = np.random.choice(all_current_task_lines, text_batch_size, replace=True)
            texts_large_batch, text_labels_large_batch = self._parse_lines(sampled_lines)
            
            tokenized_large = tokenizer(texts_large_batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            tokenized_large = {k: v.to(self._device) for k, v in tokenized_large.items()}
            txt_outputs_large = self._network(None, tokenized_large['input_ids'], tokenized_large['attention_mask'])
            
            # txt_outputs_large = self._network(image_input_for_dummy, texts_large_batch)
            # txt_outputs_large = self._network(None, texts_large_batch)
            txt_feats_large = txt_outputs_large["text_features"]
            txt_feats_large = txt_feats_large.to(self._device)
            
            current_cl_module = self._network.cl_modules[self._cur_task]

            transformed_img_feats = current_cl_module(img_feats_cur)
            transformed_txt_feats_large = current_cl_module(txt_feats_large)
            loss_epa = self._compute_asymmetric_scl(transformed_img_feats, transformed_txt_feats_large, 
                                                   labels_cur, torch.from_numpy(text_labels_large_batch).to(self._device))

            total_multimodal_loss += self.args.get('EPA_loss_weight', 1.5) * loss_epa
        
        
        if self._cur_task > 0:
            loss_cse_total = torch.tensor(0.0, device=self._device)
            
            train_trsf = self.data_manager._train_trsf
            memory_dataset = InMemoryDataset(self._image_memory_pil, self._targets_memory, transform=train_trsf)
            for h in range(self._cur_task):
                
                start_class, end_class = self._task_class_ranges[h]
                task_indices_in_memory = np.where(
                    (self._targets_memory >= start_class) & (self._targets_memory < end_class)
                )[0]

                if len(task_indices_in_memory) == 0:
                    continue

                
                img_sample_size = min(batch_size, len(task_indices_in_memory))
                sampled_indices_in_task = np.random.choice(len(task_indices_in_memory), size=img_sample_size, replace=False)
                final_indices_in_memory = task_indices_in_memory[sampled_indices_in_task]

                
                subset = Subset(memory_dataset, final_indices_in_memory)
                img_loader = DataLoader(subset, batch_size=img_sample_size, shuffle=False, num_workers=num_workers)
                
                try:
                    image_batch, image_labels_batch = next(iter(img_loader))
                    image_batch = image_batch.to(self._device)
                    image_labels_batch = image_labels_batch.to(self._device)
                except StopIteration:
                    
                    continue

                text_pool_h, text_labels_pool_h = self._get_text_memory_by_task(h)
                if text_pool_h is None: continue
                
                
                text_sample_size = min(text_batch_size, len(text_pool_h))
                
                text_indices = np.random.choice(len(text_pool_h), size=text_sample_size, replace=True) 

                text_batch = [text_pool_h[i] for i in text_indices]
                text_labels_batch = torch.from_numpy(text_labels_pool_h[text_indices]).to(self._device)
                tokenized_old = tokenizer(text_batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
                tokenized_old = {k: v.to(self._device) for k, v in tokenized_old.items()}

                combined_outputs = self._network(image_batch, tokenized_old['input_ids'], tokenized_old['attention_mask'])
                img_feats_old = combined_outputs["image_features"]
                txt_feats_old = combined_outputs["text_features"]
                txt_feats_old = txt_feats_old.to(self._device)
                
                old_cl_module = self._network.cl_modules[h]
                # img_feats_old = old_cl_module(img_outputs_old["image_features"])
                # txt_feats_old = old_cl_module(txt_outputs_old["text_features"])
                img_feats_old_transformed = old_cl_module(img_feats_old)
                txt_feats_old_transformed = old_cl_module(txt_feats_old)

                loss_cse_total += self._compute_asymmetric_scl(img_feats_old_transformed, txt_feats_old_transformed,
                    image_labels_batch,
                    text_labels_batch
                )
                total_multimodal_loss += self.args.get('CSE_loss_weight', 1.0) * loss_cse_total
            
        return total_multimodal_loss
    
    def _parse_lines(self, lines):  
        texts = []
        labels = []
        separator = self.definition.separator
        text_idx = self.definition.columns['text']
        label_idx = self.definition.columns['label']
        for line in lines:
            try:
                parts = line.strip().split(separator)
                texts.append(parts[text_idx])
                labels.append(int(parts[label_idx]))
            except (IndexError, ValueError):
                continue
        return texts, np.array(labels)
    
    def _compute_asymmetric_scl(self, image_features, text_features, image_labels, text_labels, temperature=0.07):
        device = image_features.device
        
        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)
        
        
        similarity_matrix = torch.matmul(image_features, text_features.T) / temperature
        
        mask = torch.eq(image_labels.unsqueeze(1), text_labels.unsqueeze(0)).float().to(device)
        
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()

        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
        
        loss = - mean_log_prob_pos.mean()
        
        return loss
    
    
    def _freeze_modules(self):
       
        llm = self._network.llm
        cl_modules = self._network.cl_modules
        for param in llm.parameters():
            param.requires_grad = False
        for i, module in enumerate(cl_modules):
            if i < self._cur_task:
                for param in module.parameters():
                    param.requires_grad = False
            else:
                for param in module.parameters():
                    param.requires_grad = True

def _KD_loss(pred, soft, T):
    pred = torch.log_softmax(pred / T, dim=1)
    soft = torch.softmax(soft / T, dim=1)
    return -1 * torch.mul(soft, pred).sum() / pred.shape[0]

