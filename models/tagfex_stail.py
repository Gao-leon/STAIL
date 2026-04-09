import logging
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F 
from torch.utils.data import DataLoader, Subset 
from models.base import BaseLearner, InMemoryDataset
from utils.inc_net import TagFexNet,LLMTagFexNet
from utils.toolkit import count_parameters, tensor2numpy
from sklearn.metrics import roc_auc_score
import copy

EPSILON = 1e-8

init_epoch = 160
init_lr = 0.0001
init_milestones = [100 , 140]
init_lr_decay = 0.1
init_weight_decay = 0.0005
momentum = 0.9

epochs = 120
lrate = 0.0001
milestones = [70 , 100]
lrate_decay = 0.1
batch_size = 64
text_batch_size = 128
weight_decay = 2e-4
num_workers = 8
T = 2


class TagFexWithText(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = LLMTagFexNet(args, False)


    def after_task(self):
        self._known_classes = self._total_classes
        self.last_ta_net = self._network.get_freezed_copy_ta()
        self.last_projector = self._network.get_freezed_copy_projector()
        logging.info("Exemplar size: {}".format(self.exemplar_size))
        logging.info(f"Paired text memory size: {len(self._text_memory)}")
        logging.info(f"Extra text memory size: {[len(texts) for texts in self._extra_text_memory]}")

    def incremental_train(self, data_manager, writer):
        self.data_manager = data_manager

        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(
            self._cur_task
        )
        self._task_class_ranges.append((self._known_classes, self._total_classes))
        self._network.update_fc(self._total_classes)
        self._network.add_cl_module()
        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        if self._cur_task > 0:
            for i in range(self._cur_task):
                for p in self._network.convnets[i].parameters():
                    p.requires_grad = False

        logging.info("All params: {}".format(count_parameters(self._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(self._network, True))
        )

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
            mode="train",
            appendent=self._get_memory()[0] if self._get_memory() is not None else None,
            data_aug=True  
        )

        
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,pin_memory=True
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes),source="test",  mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )
        self._freeze_modules()

       
        self._train(self.train_loader, self.test_loader, writer)
        self.build_rehearsal_memory(data_manager, self.samples_per_class)
  

    def train(self):
        self._network.train()
        # if len(self._multiple_gpus) > 1 :
        #     self._network_module_ptr = self._network.module
        # else:
        #     self._network_module_ptr = self._network
        # self._network_module_ptr.convnets[-1].train()
        # if self._cur_task >= 1:
        #     for i in range(self._cur_task):
        #         self._network_module_ptr.convnets[i].eval()
        self._network.convnets[-1].train()
        if self._cur_task >= 1:
            for i in range(self._cur_task):
                self._network.convnets[i].eval()

    def _train(self, train_loader, test_loader, writer):
        # self._network.to(self._device)
        torch.backends.cudnn.benchmark = True
        if self._cur_task == 0:
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()), 
                lr=init_lr,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=init_weight_decay,
                amsgrad=False
            )
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=init_milestones, gamma=init_lr_decay
            )
            self._init_train(train_loader, test_loader, optimizer, scheduler, writer)
        else:
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()), 
                lr=lrate,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=weight_decay,
                amsgrad=False
            )
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=milestones, gamma=lrate_decay
            )
            self._update_representation(train_loader, test_loader, optimizer, scheduler, writer)
  

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, writer):   
        tokenizer = self._network.tokenizer
        prog_bar = tqdm(range(init_epoch))
        for _, epoch in enumerate(prog_bar):
            self.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs1, inputs2, texts, targets) in enumerate(train_loader):
                inputs1, inputs2, targets = inputs1.to(self._device), inputs2.to(self._device), targets.to(self._device)
                targets=targets.view(-1)

                inputs = torch.cat([inputs1, inputs2], dim=0)
                targets = torch.cat([targets, targets], dim=0)
                duplicated_texts = list(texts) + list(texts)#与图片维度匹配
                tokenized = tokenizer(
                    duplicated_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                tokenized = {k: v.to(self._device) for k, v in tokenized.items()}
                outputs = self._network(inputs, tokenized['input_ids'], tokenized['attention_mask']) 
                logits = outputs["logits"]
                embedding = outputs["embedding"]

                # out = self._network(inputs)
                # logits = out["logits"]
                # embedding = out["embedding"]

                ce_loss = F.cross_entropy(logits, targets)
                infonce_loss = infoNCE_loss(embedding, self.args['infonce_temp'])
                loss_baseline  = ce_loss + infonce_loss * self.args['contrast_factor']

                loss_multimodal = self._compute_multimodal_losses(outputs, targets)
                loss = loss_baseline + loss_multimodal
                # loss = loss_baseline
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)


            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    init_epoch,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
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
            self.train()
            losses = 0.0
            losses_clf = 0.0
            losses_aux = 0.0
            correct, total = 0, 0
            for i, (_, inputs1, inputs2,texts, targets) in enumerate(train_loader):
                inputs1, inputs2, targets = inputs1.to(self._device), inputs2.to(self._device), targets.to(self._device)
                targets=targets.view(-1)

                inputs = torch.cat([inputs1, inputs2], dim=0)
                targets = torch.cat([targets, targets], dim=0)
                duplicated_texts = list(texts) + list(texts)
                tokenized = tokenizer(
                    duplicated_texts, 
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                tokenized = {k: v.to(self._device) for k, v in tokenized.items()}
                outputs = self._network(inputs, tokenized['input_ids'], tokenized['attention_mask']) 
                logits, aux_logits = outputs["logits"], outputs["aux_logits"]
                embedding = outputs["embedding"]
                
                # outputs = self._network(inputs)
                # logits, aux_logits = outputs["logits"], outputs["aux_logits"]
                # embedding = outputs['embedding']

                infonce_loss = infoNCE_loss(embedding, self.args['infonce_temp'])
                loss_clf = F.cross_entropy(logits, targets)
                aux_targets = targets.clone()
                aux_targets = torch.where(
                    aux_targets - self._known_classes + 1 > 0,
                    aux_targets - self._known_classes + 1,
                    0,
                )
                loss_aux = F.cross_entropy(aux_logits, aux_targets)
                predicted_feature = outputs['predicted_feature']
                old_ta_feature = self.last_ta_net(inputs.contiguous())['features']
                kd_loss = infoNCE_distill_loss(self.last_projector(predicted_feature), self.last_projector(old_ta_feature), self.args['infonce_kd_temp'])
                trans_logits = outputs["trans_logits"]
                cur_task_mask = (targets >= self._known_classes)
                trans_cls_loss = F.cross_entropy(trans_logits[cur_task_mask], targets[cur_task_mask] - self._known_classes)

                if trans_cls_loss < loss_clf:
                    T = self.args['kd_temp']
                    transfer_loss = F.kl_div((logits[cur_task_mask][:, self._known_classes:] / T).log_softmax(dim=1), (trans_logits.detach()[cur_task_mask] / T).softmax(dim=1), reduction='batchmean')
                else:
                    transfer_loss = torch.tensor(0., device=self._device)

                auto_kd_factor = self._known_classes / self._total_classes
                loss_baseline = loss_clf + \
                self.args['aux_factor'] * loss_aux + \
                self.args['contrast_factor'] * (infonce_loss * (1 - auto_kd_factor) + self.args['contrast_kd_factor'] * kd_loss * auto_kd_factor) + \
                self.args['trans_cls_factor'] * trans_cls_loss + \
                self.args['transfer_factor'] * transfer_loss  

                loss_multimodal = self._compute_multimodal_losses(outputs, targets)
                loss = loss_baseline + loss_multimodal      

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                losses_aux += loss_aux.item()
                losses_clf += loss_clf.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Loss_clf {:.3f}, Loss_aux {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    losses_clf / len(train_loader),
                    losses_aux / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Loss_clf {:.3f}, Loss_aux {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    losses_clf / len(train_loader),
                    losses_aux / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)
        logging.info(info)

    def _compute_multimodal_losses(self, outputs, targets):
        """计算并返回所有多模态损失的总和。"""
        image_features = outputs["image_features"]
        paired_text_features = outputs["text_features"] 
        paired_text_features = paired_text_features.to(image_features.device)
        total_multimodal_loss = torch.tensor(0.0, device=self._device)
        tokenizer =  self._network.tokenizer
        paired_text_features_aug = self._network.text_aug_dropout(paired_text_features)
        
        loss_dsa = F.mse_loss(image_features, paired_text_features_aug)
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
            
            txt_feats_large = txt_outputs_large["text_features"]
            txt_feats_large = txt_feats_large.to(self._device)
            txt_feats_large_aug = self._network.text_aug_dropout(txt_feats_large)

            # if isinstance(self._network, nn.DataParallel):
            #     current_cl_module = self._network.module.cl_modules[self._cur_task]
            # else:
            #     current_cl_module = self._network.cl_modules[self._cur_task]
            current_cl_module = self._network.cl_modules[self._cur_task]

            transformed_img_feats = current_cl_module(img_feats_cur)
            
            transformed_txt_feats_large = current_cl_module(txt_feats_large_aug)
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
                txt_feats_old_aug = self._network.text_aug_dropout(txt_feats_old)
                old_cl_module = self._network.cl_modules[h]
                img_feats_old_transformed = old_cl_module(img_feats_old)
                txt_feats_old_transformed = old_cl_module(txt_feats_old_aug)

                loss_cse_total += self._compute_asymmetric_scl(img_feats_old_transformed, txt_feats_old_transformed,
                    # img_feats_old,
                    # txt_feats_old,
                    image_labels_batch,
                    text_labels_batch
                )
                total_multimodal_loss += self.args.get('CSE_loss_weight', 10) * loss_cse_total
            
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

def infoNCE_loss(feats, t):
    cos_sim = F.cosine_similarity(feats[:,None,:], feats[None,:,:], dim=-1)
    # Mask out cosine similarity to itself
    self_mask = torch.eye(cos_sim.shape[0], dtype=torch.bool, device=cos_sim.device)
    cos_sim.masked_fill_(self_mask, -9e15)
    # Find positive example -> batch_size//2 away from the original example
    pos_mask = self_mask.roll(shifts=cos_sim.shape[0]//2, dims=0)
    # InfoNCE loss
    cos_sim = cos_sim / t
    nll = -cos_sim[pos_mask] + torch.logsumexp(cos_sim, dim=-1)
    nll = nll.mean()

    return nll

def infoNCE_distill_loss(p_feats, z_feats, t):
    # print(p_feats.shape, z_feats.shape)
    cos_sim = F.cosine_similarity(p_feats[:,None,:], z_feats[None,:,:], dim=-1)
    # Mask out cosine similarity to itself
    self_mask = torch.eye(cos_sim.shape[0], dtype=torch.bool, device=cos_sim.device)
    cos_sim.masked_fill_(self_mask, -9e15)
    # Find positive example -> batch_size//2 away from the original example
    pos_mask = self_mask.roll(shifts=cos_sim.shape[0]//2, dims=0)
    # InfoNCE loss
    cos_sim = cos_sim / t
    nll = -cos_sim[pos_mask] + torch.logsumexp(cos_sim, dim=-1)
    nll = nll.mean()

    return nll
