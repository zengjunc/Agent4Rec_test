import argparse
import copy
import datetime
import gc
import itertools
import json
import math
import numpy as np
import os
import pickle
import random
import time
from datetime import datetime
from scipy.sparse import csr_matrix
from tqdm import tqdm

import faiss
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data._utils.collate import default_collate

class Crop(object):
    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        seq_len = len([x for x in sequence if x != 0])
        if seq_len <= 1:
            return ([sequence[-1]] if seq_len > 0 else [0], [sequence[-1]] if seq_len > 0 else [0]), 0
        crop_len = max(1, int(seq_len * self.tao))
        start = random.randint(0, seq_len - crop_len)
        cropped = sequence[start:start + crop_len]
        return (cropped, sequence), 0

class Mask(object):
    def __init__(self, gamma=0.7):
        self.gamma = gamma

    def __call__(self, seq):
        seq_len = len(seq)
        mask_len = max(1, int(seq_len * self.gamma))
        masked_indices = random.sample(range(seq_len), mask_len)
        masked_seq = seq.copy()
        for idx in masked_indices:
            masked_seq[idx] = 0
        return masked_seq, 1

class Reorder(object):
    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, seq):
        seq_len = len(seq)
        reorder_len = max(1, int(seq_len * self.beta))
        start = random.randint(0, seq_len - reorder_len)
        segment = seq[start:start + reorder_len]
        random.shuffle(segment)
        reordered_seq = seq[:start] + segment + seq[start + reorder_len:]
        return reordered_seq, 2

class Pooling(object):
    def __init__(self, cmp_ids, omega=0.5):
        self.cmp_ids = cmp_ids
        self.omega = omega

    def __call__(self, seq):
        seq_len = len(seq)
        pool_len = max(1, int(seq_len * self.omega))
        pooled_seq = seq.copy()
        start = random.randint(0, seq_len - pool_len)
        for i in range(start, start + pool_len):
            pooled_seq[i] = self.cmp_ids
        return (pooled_seq, seq), 3

# 随机选取两种方式增强
class Random(object):
    def __init__(self, args, tao=0.2, gamma=0.7, beta=0.2, omega=0.5):
        self.data_augmentation_methods = [
            Crop(tao=tao),
            Mask(gamma=gamma),
            Reorder(beta=beta),
            Pooling(cmp_ids=args.compress_id, omega=omega)
        ]
        self.weights = [1] * len(self.data_augmentation_methods)
        print("Total augmentation numbers: ", len(self.data_augmentation_methods))

    def __call__(self, sequence):
        aug_type = []
        augment_method_idx_1 = random.randint(0, len(self.data_augmentation_methods) - 1)
        aug_type.append(augment_method_idx_1)
        augment_method_1 = self.data_augmentation_methods[augment_method_idx_1]

        weights = self.weights.copy()
        weights[augment_method_idx_1] += len(weights) - 2

        augment_method_idx_2 = random.choices(list(range(len(weights))), weights, k=1)[0]
        aug_type.append(augment_method_idx_2)
        augment_method_2 = self.data_augmentation_methods[augment_method_idx_2]

        result1, type1 = augment_method_1(sequence)
        result2, type2 = augment_method_2(sequence)
        return [result1, result2], [type1, type2]

class RecWithContrastiveLearningDataset(Dataset):
    def __init__(self, args, user_seq, test_neg_items=None, data_type="train", similarity_model_type="offline"):
        self.args = args
        self.user_seq = user_seq
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length
        self.augmentations = {
            "crop": Crop(tao=args.tao),
            "mask": Mask(gamma=args.gamma),
            "reorder": Reorder(beta=args.beta),
            "pooling": Pooling(cmp_ids=args.compress_id, omega=args.omega),
            "random": Random(args, tao=args.tao, gamma=args.gamma, beta=args.beta, omega=args.omega),
        }
        if self.args.augment_type not in self.augmentations:
            raise ValueError(f"augmentation type: '{self.args.augment_type}' is invalided")
        print(f"Creating Contrastive Learning Dataset using '{self.args.augment_type}' data augmentation")
        self.base_transform = self.augmentations[self.args.augment_type]
        self.n_views = self.args.n_views

    def _one_pair_data_augmentation(self, input_ids):
        augmented_seqs = []
        augmented_input_ids, aug_type = self.base_transform(input_ids)
        if aug_type is None:
            raise ValueError(f"aug_type is None for input_ids: {input_ids}")
        for num, aug_ids in enumerate(augmented_input_ids):
            # 处理Crop或Pooling返回的元组（增强序列，原始序列）
            if isinstance(aug_ids, tuple):
                pad_len = self.max_len - len(aug_ids[0])
                crop_pad = self.max_len - len(aug_ids[1])
                crop_input_ids = [0] * crop_pad + aug_ids[1]
                crop_input_ids = crop_input_ids[-self.max_len:]
                aug_ids = [0] * pad_len + aug_ids[0]
                aug_ids = aug_ids[-self.max_len:]
                augmented_seqs.append(torch.tensor(aug_ids, dtype=torch.long))
                augmented_seqs.append(torch.tensor(crop_input_ids, dtype=torch.long))
                augmented_seqs.append(torch.tensor(aug_type[num], dtype=torch.long))
            # 处理Mask或Reorder返回的单个序列
            else:
                pad_len = self.max_len - len(aug_ids)
                aug_ids = [0] * pad_len + aug_ids
                aug_ids = aug_ids[-self.max_len:]
                assert len(aug_ids) == self.max_len
                augmented_seqs.append(torch.tensor(aug_ids, dtype=torch.long))
                augmented_seqs.append(torch.zeros(self.max_len, dtype=torch.long))
                augmented_seqs.append(torch.tensor(aug_type[num], dtype=torch.long))
        return augmented_seqs

    def _process_sequence_label_signal(self, seq_label_signal):
        seq_class_label = torch.tensor(seq_label_signal, dtype=torch.long)
        return seq_class_label

    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer):
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = [0] * pad_len + copied_input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        copied_input_ids = copied_input_ids[-self.max_len :]
        target_pos = target_pos[-self.max_len :]
        target_neg = target_neg[-self.max_len :]

        assert len(copied_input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[user_id]
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(copied_input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(copied_input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
            )

        return cur_rec_tensors

    def __getitem__(self, index):
        user_id = index
        items = self.user_seq[index]
        assert self.data_type in {"train", "valid", "test"}

        if self.data_type == "train":
            input_ids = items[:-3]
            target_pos = items[1:-2]
            seq_label_signal = items[-2]
            answer = [0]
        elif self.data_type == "valid":
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]
        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]

        if self.data_type == "train":
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, target_pos, answer)
            cf_tensors_list = []
            total_augmentaion_pairs = nCr(self.n_views, 2)
            for i in range(total_augmentaion_pairs):
                cf_tensors_list.append(self._one_pair_data_augmentation(input_ids))
            seq_class_label = self._process_sequence_label_signal(seq_label_signal)
            return cur_rec_tensors, cf_tensors_list, seq_class_label
        elif self.data_type == "valid":
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, target_pos, answer)
            return cur_rec_tensors
        else:
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, target_pos, answer)
            return cur_rec_tensors

    def __len__(self):
        return len(self.user_seq)

class SASRecDataset(Dataset):
    def __init__(self, args, user_seq, test_neg_items=None, data_type="train"):
        self.args = args
        self.user_seq = user_seq
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length

    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer):
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        input_ids = input_ids[-self.max_len :]
        target_pos = target_pos[-self.max_len :]
        target_neg = target_neg[-self.max_len :]

        assert len(input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[user_id]
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
            )

        return cur_rec_tensors

    def __getitem__(self, index):
        user_id = index
        items = self.user_seq[index]
        assert self.data_type in {"train", "valid", "test"}

        if self.data_type == "train":
            input_ids = items[:-3]
            target_pos = items[1:-2]
            answer = [0]
        elif self.data_type == "valid":
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]
        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]

        return self._data_sample_rec_task(user_id, items, input_ids, target_pos, answer)

    def __len__(self):
        return len(self.user_seq)

# 实现原型对比损失（Prototype Contrastive Loss）
class PCLoss(nn.Module):
    def __init__(self, temperature, device, contrast_mode="all"):
        super(PCLoss, self).__init__()
        self.contrast_mode = contrast_mode
        self.criterion = NCELoss(temperature, device)

    def forward(self, batch_sample_one, batch_sample_two, intents, intent_ids):
        mean_pcl_loss = 0
        if intent_ids is not None:
            for intent, intent_id in zip(intents, intent_ids):
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_id)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_id)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)
        else:
            for intent in intents:
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_ids=None)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_ids=None)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)
        return mean_pcl_loss

# 实现监督对比损失（Supervised Contrastive Loss）
class SupConLoss(nn.Module):
    def __init__(self, temperature, device, contrast_mode="all"):
        super(SupConLoss, self).__init__()
        self.device = device
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.total_calls = 0
        self.call_with_repeat_seq = 0

    def forward(self, features, intents=None, mask=None):
        if intents is not None:
            unique_intents = torch.unique(intents)
            if unique_intents.shape[0] != intents.shape[0]:
                self.call_with_repeat_seq += 1
            self.total_calls += 1
        if len(features.shape) < 3:
            raise ValueError("`features` needs to be [bsz, n_views, ...]," "at least 3 dimensions are required")
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        features = F.normalize(features, dim=2)
        batch_size = features.shape[0]
        if intents is not None and mask is not None:
            raise ValueError("Cannot define both `labels` and `mask`")
        elif intents is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(self.device)
        elif intents is not None:
            intents = intents.contiguous().view(-1, 1)
            if intents.shape[0] != batch_size:
                raise ValueError("Num of labels does not match num of features")
            mask = torch.eq(intents, intents.T).float().to(self.device)
        else:
            mask = mask.float().to(self.device)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError("Unknown mode: {}".format(self.contrast_mode))
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, torch.arange(batch_size * anchor_count).view(-1, 1).to(self.device), 0
        )
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()
        return loss

# 实现Noise Contrastive Estimation (NCE)损失
class NCELoss(nn.Module):
    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)

    def forward(self, batch_sample_one, batch_sample_two, intent_ids=None):
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T) / self.temperature
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T) / self.temperature
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        d = sim12.shape[-1]
        if intent_ids is not None:
            intent_ids = intent_ids.contiguous().view(-1, 1)
            mask_11_22 = torch.eq(intent_ids, intent_ids.T).long().to(self.device)
            sim11[mask_11_22 == 1] = float("-inf")
            sim22[mask_11_22 == 1] = float("-inf")
            eye_metrix = torch.eye(d, dtype=torch.long).to(self.device)
            mask_11_22[eye_metrix == 1] = 0
            sim12[mask_11_22 == 1] = float("-inf")
        else:
            mask = torch.eye(d, dtype=torch.long).to(self.device)
            sim11[mask == 1] = float("-inf")
            sim22[mask == 1] = float("-inf")
        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        nce_loss = self.criterion(logits, labels)
        return nce_loss

class NTXent(nn.Module):
    LARGE_NUMBER = 1e9

    def __init__(self, tau=1.0, gpu=None, multiplier=2, distributed=False):
        super().__init__()
        self.tau = tau
        self.multiplier = multiplier
        self.distributed = distributed
        self.norm = 1.0

    def forward(self, batch_sample_one, batch_sample_two):
        z = torch.cat([batch_sample_one, batch_sample_two], dim=0)
        n = z.shape[0]
        assert n % self.multiplier == 0
        z = F.normalize(z, p=2, dim=1) / np.sqrt(self.tau)
        logits = z @ z.t()
        logits[np.arange(n), np.arange(n)] = -self.LARGE_NUMBER
        logprob = F.log_softmax(logits, dim=1)
        m = self.multiplier
        labels = (np.repeat(np.arange(n), m) + np.tile(np.arange(m) * n // m, n)) % n
        labels = labels.reshape(n, m)[:, 1:].reshape(-1)
        loss = -logprob[np.repeat(np.arange(n), m - 1), labels].sum() / n / (m - 1) / self.norm
        return loss

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def swish(x):
    return x * torch.sigmoid(x)

ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias

class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads)
            )
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

# ffN
class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act
        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

class KMeans(object):
    def __init__(self, num_cluster, seed, hidden_size, gpu_id=0, device=None):
        self.seed = seed
        self.num_cluster = int(num_cluster)
        self.max_points_per_centroid = 4096
        self.min_points_per_centroid = 0
        self.gpu_id = int(gpu_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_size = int(hidden_size)
        self.clus, self.cpu_index, self.gpu_index, self.use_gpu = self.__init_cluster(self.hidden_size)
        self.centroids = []

    def __init_cluster(self, hidden_size, verbose=False, niter=20, nredo=5, max_points_per_centroid=4096, min_points_per_centroid=0):
        print(" cluster train iterations:", niter)
        clus = faiss.Clustering(hidden_size, self.num_cluster)
        clus.verbose = verbose
        clus.niter = niter
        clus.nredo = nredo
        clus.seed = self.seed
        clus.max_points_per_centroid = max_points_per_centroid
        clus.min_points_per_centroid = min_points_per_centroid
        cpu_index = faiss.IndexFlatL2(hidden_size)
        use_gpu = False
        gpu_index = None
        try:
            ngpus = faiss.get_num_gpus()
        except Exception:
            ngpus = 0
        if ngpus > 0 and 0 <= self.gpu_id < ngpus:
            print(f"[KMeans] creating GPU index on device {self.gpu_id} (faiss.get_num_gpus()={ngpus})")
            try:
                res = faiss.StandardGpuResources()
                cfg = faiss.GpuIndexFlatConfig()
                cfg.useFloat16 = False
                cfg.device = self.gpu_id
                gpu_index = faiss.GpuIndexFlatL2(res, hidden_size, cfg)
                use_gpu = True
            except Exception as e:
                print(f"[KMeans] could not create GPU index ({e}), falling back to CPU only.")
                gpu_index = None
                use_gpu = False
        else:
            print(f"[KMeans] GPU not used: faiss.get_num_gpus()={ngpus}, requested gpu_id={self.gpu_id}")
        return clus, cpu_index, gpu_index, use_gpu

    def train(self, x):
        if isinstance(x, np.ndarray):
            features = x
        elif isinstance(x, torch.Tensor):
            features = x.cpu().numpy()
        else:
            raise ValueError("train expects numpy array or torch tensor")
        assert features.ndim == 2, f"features must be 2D, got shape {features.shape}"
        assert features.shape[1] == self.hidden_size, f"Feature dim mismatch: got {features.shape[1]}, expected {self.hidden_size}"
        if features.dtype != np.float32:
            print(f"[KMeans] Warning: converting features dtype {features.dtype} -> float32")
            features = features.astype('float32')
        if isinstance(features, torch.Tensor):
            if not features.is_contiguous():
                features = features.contiguous()
        elif isinstance(features, np.ndarray):
            if not features.flags['C_CONTIGUOUS']:
                features = np.ascontiguousarray(features)
        else:
            raise TypeError(f"Unsupported feature type: {type(features)}")
        print(f"[KMeans] Training on CPU index: data shape {features.shape}, hidden_size {self.hidden_size}")
        if features.shape[0] > self.num_cluster:
            self.clus.train(features, self.cpu_index)
        else:
            raise RuntimeError(f"Not enough points {features.shape[0]} for {self.num_cluster} clusters")
        centroids = faiss.vector_to_array(self.clus.centroids).reshape(self.num_cluster, self.hidden_size)
        centroids = torch.from_numpy(centroids.astype('float32')).to(self.device)
        self.centroids = nn.functional.normalize(centroids, p=2, dim=1)
        if self.use_gpu and self.gpu_index is not None:
            try:
                tmp_cpu = faiss.IndexFlatL2(self.hidden_size)
                tmp_cpu.add(centroids.cpu().numpy())
                faiss.copy_index_to_gpu(faiss.StandardGpuResources(), self.gpu_id, tmp_cpu, self.gpu_index)
            except Exception as e:
                print(f"[KMeans] Warning: failed to update gpu_index: {e}")

    def query(self, x):
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if x.dtype != np.float32:
            x = x.astype('float32')
        if isinstance(x, torch.Tensor):
            if not x.is_contiguous():
                x = x.contiguous()
        elif isinstance(x, np.ndarray):
            if not x.flags['C_CONTIGUOUS']:
                x = np.ascontiguousarray(x)
        else:
            raise TypeError(f"Unsupported feature type: {type(x)}")
        idx = self.gpu_index if (self.use_gpu and self.gpu_index is not None) else self.cpu_index
        D, I = idx.search(x, 1)
        seq2cluster = [int(n[0]) for n in I]
        negcluster = []
        for i, num in enumerate(seq2cluster):
            neg = random.randint(0, self.num_cluster - 1)
            while neg == num:
                neg = random.randint(0, self.num_cluster - 1)
            negcluster.append(neg)
        negcluster = torch.LongTensor(negcluster).to(self.device)
        seq2cluster = torch.LongTensor(seq2cluster).to(self.device)
        return seq2cluster, self.centroids[seq2cluster], self.centroids[negcluster]

class SASRecModel(nn.Module):
    def __init__(self, args):
        super(SASRecModel, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
        self.criterion = nn.BCELoss(reduction="none")
        self.apply(self.init_weights)

    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def add_position_embedding_4_compress(self, aug_sequence, crop_sequence):
        seq_length = aug_sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=aug_sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(aug_sequence)
        crop_embeddings = self.item_embeddings(crop_sequence)
        crop_vector = crop_embeddings.mean(dim=1)
        crop_pos = (aug_sequence == self.args.compress_id).nonzero(as_tuple=False)
        item_embeddings = self.item_embeddings(aug_sequence)
        for pos in crop_pos:
            item_embeddings[pos[0], pos[1]] = crop_vector[pos[0]]
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def forward(self, input_ids, crop_ids=None):
        if crop_ids is not None:
            attention_mask = (input_ids > 0).long()
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            max_len = attention_mask.size(-1)
            attn_shape = (1, max_len, max_len)
            subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
            subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
            subsequent_mask = subsequent_mask.long()
            if self.args.cuda_condition:
                subsequent_mask = subsequent_mask.cuda()
            extended_attention_mask = extended_attention_mask * subsequent_mask
            extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            sequence_emb = self.add_position_embedding_4_compress(input_ids, crop_ids)
        else:
            attention_mask = (input_ids > 0).long()
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            max_len = attention_mask.size(-1)
            attn_shape = (1, max_len, max_len)
            subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
            subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
            subsequent_mask = subsequent_mask.long()
            if self.args.cuda_condition:
                subsequent_mask = subsequent_mask.cuda()
            extended_attention_mask = extended_attention_mask * subsequent_mask
            extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            sequence_emb = self.add_position_embedding(input_ids)
        item_encoded_layers = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
        sequence_output = item_encoded_layers[-1]
        return sequence_output

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

class Trainer:
    def __init__(self, model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, args):
        self.args = args
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        self.model = model
        self.num_clusters = [int(i) for i in self.args.num_clusters.split(",")]
        self.clusters = []
        # 多意图聚类，目前是就一个的，没有多层次
        for num_intent_cluster in self.num_clusters:
            cluster = KMeans(
                num_cluster=num_intent_cluster,
                seed=self.args.seed,
                hidden_size=self.args.hidden_size,
                gpu_id=self.args.gpu_id,
                device=self.device,
            )
            self.clusters.append(cluster)
        self.total_augmentaion_pairs = nCr(self.args.n_views, 2)
        projection_input_dim = self.args.hidden_size if self.args.seq_representation_type == "mean" else self.args.max_seq_length * self.args.hidden_size
        # # 定义投影层：将序列表示投影到对比学习空间（用于计算相似性）
        self.projection = nn.Sequential(
            nn.Linear(projection_input_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.args.hidden_size, bias=True),
        )
        # 定义稳定性判别器：用于对抗学习，判别序列的稳定性（2类输出：稳定/不稳定）
        self.stability_discriminator = nn.Sequential(
            nn.Linear(projection_input_dim, 512, bias=False),
            nn.Dropout(),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
            nn.Dropout(),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)
        )
        # 定义增强类型判别器：用于判别增强方法类型（4类输出，对应4种增强：Crop/Mask/Reorder/Pooling）
        self.augmentation_discriminator = nn.Sequential(
            nn.Linear(projection_input_dim, 512, bias=False),
            nn.Dropout(),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
            nn.Dropout(),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4)
        )
        # 定义梯度反转层（GRL）：用于对抗训练，反转梯度以对抗判别器
        self.grl_layer = GRL(1.0)
        if self.cuda_condition:
            self.model.cuda()
            self.projection.cuda()
            self.stability_discriminator.cuda()
            self.augmentation_discriminator.cuda()
        self.train_dataloader = train_dataloader
        self.cluster_dataloader = cluster_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam([{'params': self.model.parameters()}, {'params': self.stability_discriminator.parameters()},
                           {'params': self.augmentation_discriminator.parameters()}],
                          lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)
        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))
        self.cf_criterion = NCELoss(self.args.temperature, self.device)
        self.pcl_criterion = PCLoss(self.args.temperature, self.device)
        self.class_criterion = nn.CrossEntropyLoss()

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader, self.cluster_dataloader)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, full_sort=full_sort, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, full_sort=full_sort, train=False)

    def iteration(self, epoch, dataloader, cluster_dataloader=None, full_sort=True, train=True):
        str_code = "train" if train else "test"
        if train:
            print("Clustering For Category Feature Representation:")
            self.model.eval()
            kmeans_training_data = []
            rec_cf_data_iter = tqdm(enumerate(cluster_dataloader), total=len(cluster_dataloader))
            for i, (rec_batch, _, _) in rec_cf_data_iter:
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                _, input_ids, target_pos, target_neg, _ = rec_batch
                sequence_output = self.model(input_ids)
                if self.args.seq_representation_type == "mean":
                    sequence_output = torch.mean(sequence_output, dim=1, keepdim=False)
                sequence_output = sequence_output.view(sequence_output.shape[0], -1)
                sequence_output = sequence_output.detach().cpu().numpy()
                kmeans_training_data.append(sequence_output)
            kmeans_training_data = np.concatenate(kmeans_training_data, axis=0)
            print("Training Clusters:")
            for i, cluster in tqdm(enumerate(self.clusters), total=len(self.clusters)):
                cluster.train(kmeans_training_data)
                self.clusters[i] = cluster
            del kmeans_training_data
            gc.collect()
            # 训练完得到新的聚类中心，删除训练数据
            class_ls = 0
            print("Performing Rec model Training:")
            self.model.train()
            rec_avg_loss = 0.0
            cl_sum_avg_loss = 0.0
            joint_avg_loss = 0.0
            rec_cf_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))
            for i, (rec_batch, cl_batches, seq_class_label_batches) in rec_cf_data_iter:
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                _, input_ids, target_pos, target_neg, _ = rec_batch
                sequence_output = self.model(input_ids)
                rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg)
                cl_losses = []  # 对比学习损失列表
                for cl_crop_batch in cl_batches:  # 遍历每个对比学习批次对
                    crop_batch = [cl_crop_batch[1], cl_crop_batch[4]]  # 裁剪序列批次
                    cl_batch = [cl_crop_batch[0], cl_crop_batch[3]]  # 增强序列批次
                    aug_type = [cl_crop_batch[2], cl_crop_batch[5]]  # 增强类型
                    # 调用子类方法计算对比损失和分类损失
                    cl_loss1, class_loss = self._instance_cl_one_pair_contrastive_learning(
                        cl_batch, crop_batch, aug_type, intent_ids=seq_class_label_batches
                    )
                    cl_losses.append(self.args.nsl_weight * cl_loss1)  # 加权对比损失（nsl_weight：噪声对比权重）
                    cl_losses.append(self.args.discriminator_weight * class_loss)  # 加权分类损失（判别器权重）
                    class_ls += class_loss.item()  # 累加分类损失
                joint_loss = self.args.nip_weight * rec_loss  # 加权推荐损失（nip_weight：推荐任务权重）
                for cl_loss in cl_losses:
                    joint_loss += cl_loss  # 累加对比和分类损失，形成联合损失
                self.optim.zero_grad()
                joint_loss.backward()
                self.optim.step()
                rec_avg_loss += rec_loss.item() # 累加推荐损失
                for i, cl_loss in enumerate(cl_losses):
                    cl_sum_avg_loss += cl_loss.item() # 累加对比损失
                joint_avg_loss += joint_loss.item() # 累加联合损失
            post_fix = {
                "epoch": epoch,
                "rec_avg_loss": "{:.4f}".format(rec_avg_loss / len(rec_cf_data_iter)),
                "joint_avg_loss": "{:.4f}".format(joint_avg_loss / len(rec_cf_data_iter)),
            }
            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))
            with open(self.args.log_file, "a") as f:
                f.write(str(post_fix) + "\n")
        else:
            rec_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))
            self.model.eval()
            pred_list = None
            if full_sort:
                answer_list = None
                for i, batch in rec_data_iter:
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, target_neg, answers = batch
                    recommend_output = self.model(input_ids)
                    recommend_output = recommend_output[:, -1, :]
                    rating_pred = self.predict_full(recommend_output)
                    rating_pred = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()
                    rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                    ind = np.argpartition(rating_pred, -20)[:, -20:]
                    arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                    batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
                    if i == 0:
                        pred_list = batch_pred_list
                        answer_list = answers.cpu().data.numpy()
                    else:
                        pred_list = np.append(pred_list, batch_pred_list, axis=0)
                        answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)
                return self.get_full_sort_score(epoch, answer_list, pred_list)
            else:
                for i, batch in rec_data_iter:
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, target_neg, answers, sample_negs = batch
                    recommend_output = self.model(input_ids)
                    test_neg_items = torch.cat((answers, sample_negs), -1)
                    recommend_output = recommend_output[:, -1, :]
                    test_logits = self.predict_sample(recommend_output, test_neg_items)
                    test_logits = test_logits.cpu().detach().numpy().copy()
                    if i == 0:
                        pred_list = test_logits
                    else:
                        pred_list = np.append(pred_list, test_logits, axis=0)
                return self.get_sample_scores(epoch, pred_list)

    def get_sample_scores(self, epoch, pred_list):
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        HIT_1, NDCG_1, MRR = get_metric(pred_list, 1)
        HIT_5, NDCG_5, MRR = get_metric(pred_list, 5)
        HIT_10, NDCG_10, MRR = get_metric(pred_list, 10)
        post_fix = {
            "Epoch": epoch,
            "HIT@1": "{:.4f}".format(HIT_1),
            "NDCG@1": "{:.4f}".format(NDCG_1),
            "HIT@5": "{:.4f}".format(HIT_5),
            "NDCG@5": "{:.4f}".format(NDCG_5),
            "HIT@10": "{:.4f}".format(HIT_10),
            "NDCG@10": "{:.4f}".format(NDCG_10),
            "MRR": "{:.4f}".format(MRR),
        }
        post_fix_dic = {
            "HIT@5": HIT_1,
            "NDCG@5": NDCG_1,
            "HIT@10": HIT_5,
            "NDCG@10": NDCG_5,
            "HIT@20": HIT_10,
            "NDCG@20": NDCG_10,
        }
        print(post_fix)
        with open(self.args.log_file, "a") as f:
            f.write(str(post_fix) + "\n")
        return [HIT_1, NDCG_1, HIT_5, NDCG_5, HIT_10, NDCG_10, MRR], str(post_fix), post_fix_dic

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HIT@5": "{:.4f}".format(recall[0]),
            "NDCG@5": "{:.4f}".format(ndcg[0]),
            "HIT@10": "{:.4f}".format(recall[1]),
            "NDCG@10": "{:.4f}".format(ndcg[1]),
            "HIT@20": "{:.4f}".format(recall[3]),
            "NDCG@20": "{:.4f}".format(ndcg[3]),
        }
        post_fix_dic = {
            "HIT@5": recall[0],
            "NDCG@5": ndcg[0],
            "HIT@10": recall[1],
            "NDCG@10": ndcg[1],
            "HIT@20": recall[3],
            "NDCG@20": ndcg[3],
        }
        print(post_fix)
        with open(self.args.log_file, "a") as f:
            f.write(str(post_fix) + "\n")
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix), post_fix_dic

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name))

    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.args.hidden_size)
        pos_logits = torch.sum(pos * seq_emb, -1)
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * self.model.args.max_seq_length).float()
        loss = torch.sum(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)
        return loss

    def predict_sample(self, seq_out, test_neg_sample):
        test_item_emb = self.model.item_embeddings(test_neg_sample)
        test_logits = torch.bmm(test_item_emb, seq_out.unsqueeze(-1)).squeeze(-1)
        return test_logits

    def predict_full(self, seq_out):
        test_item_emb = self.model.item_embeddings.weight
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred

# 扩展Trainer，实现具体的对比学习逻辑，还要了解的模块
class SparseEnNetTrainer(Trainer):
    def __init__(self, model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, args):
        super(SparseEnNetTrainer, self).__init__(
            model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, args
        )

    def _instance_cl_one_pair_contrastive_learning(self, inputs, crops, aug_types, intent_ids=None):
        bsz = inputs[0].shape[0]
        cl_sequence_outputs = []
        for i in range(2):
            if crops[i].shape[0] == 1 and torch.all(crops[i] == 0):
                continue
            crop_batch = crops[i].to(self.device)
            input_batch = inputs[i].to(self.device)
            is_pooling = (aug_types[i] == 3).all() if aug_types[i].numel() > 1 else aug_types[i] == 3
            if is_pooling:
                sequence_output = self.model(input_batch, crop_ids=crop_batch)
            else:
                sequence_output = self.model(input_batch)
            if self.args.seq_representation_type == "mean":
                sequence_output = torch.mean(sequence_output, dim=1, keepdim=False)
            sequence_output = sequence_output.view(sequence_output.shape[0], -1)
            sequence_output = self.projection(sequence_output)
            cl_sequence_outputs.append(sequence_output)
        if len(cl_sequence_outputs) != 2:
            return torch.tensor(0.0).to(self.device), torch.tensor(0.0).to(self.device)
        cl_sequence_flatten = torch.cat(cl_sequence_outputs, dim=0)
        cl_output_slice = torch.split(cl_sequence_flatten, bsz)
        stability_output = self.stability_discriminator(self.grl_layer(cl_sequence_flatten))
        augmentation_output = self.augmentation_discriminator(self.grl_layer(cl_sequence_flatten))
        stability_labels = torch.cat([torch.ones(bsz), torch.zeros(bsz)]).long().to(self.device)
        augmentation_labels = torch.cat([aug_types[0], aug_types[1]]).long().to(self.device)
        stability_loss = self.class_criterion(stability_output, stability_labels)
        augmentation_loss = self.class_criterion(augmentation_output, augmentation_labels)
        class_loss = stability_loss + augmentation_loss
        intents, negintents = [], []
        sequence_output = cl_sequence_outputs[0].detach().cpu().numpy()
        for cluster in self.clusters:
            intent_id, seq2intent, negintent = cluster.query(sequence_output)
            intents.append(seq2intent)
            negintents.append(negintent)
        cl_loss = self.pcl_criterion(cl_output_slice[0], cl_output_slice[1], intents=negintents, intent_ids=None)
        if self.args.de_noise and intent_ids is not None:
            cl_loss += self.pcl_criterion(cl_output_slice[0], cl_output_slice[1], intents=intents, intent_ids=intent_ids)
        else:
            cl_loss += self.pcl_criterion(cl_output_slice[0], cl_output_slice[1], intents=intents, intent_ids=None)
        return cl_loss, class_loss

class Grl_func(Function):
    def __init__(self):
        super(Grl_func, self).__init__()

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.save_for_backward(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        lambda_, = ctx.saved_tensors
        grad_input = grad_output.clone()
        return -lambda_ * grad_input, None

# 实现梯度反转层，用于对抗学习
class GRL(nn.Module):
    def __init__(self, lambda_=0.):
        super(GRL, self).__init__()
        self.lambda_ = torch.tensor(lambda_)

    def forward(self, x):
        return Grl_func.apply(x, self.lambda_)

def get_lambda(epoch, gamma=10, max_epoch=300):
    epoch = epoch / max_epoch
    return 2 / (1 + np.exp(-gamma * epoch)) - 1

def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def nCr(n, r):
    f = math.factorial
    return f(n) // f(r) // f(n - r)

def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"{path} created")

def neg_sample(item_set, item_size):
    item = random.randint(1, item_size - 1)
    max_attempts = 100
    attempts = 0
    while item in item_set and attempts < max_attempts:
        item = random.randint(1, item_size - 1)
        attempts += 1
    if attempts >= max_attempts:
        raise ValueError(f"Cannot find valid negative sample for item_set: {item_set}")
    return item

class EarlyStopping:
    def __init__(self, checkpoint_path, patience=10, verbose=False, delta=0):
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta

    def compare(self, score):
        for i in range(len(score)):
            if score[i] > self.best_score[i] + self.delta:
                return False
        return True

    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.score_min = np.array([0] * len(score))
            self.save_checkpoint(score, model)
        elif self.compare(score):
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(score, model)
            self.counter = 0

    def save_checkpoint(self, score, model):
        if self.verbose:
            print(f"Validation score increased.  Saving model ...")
        torch.save(model.state_dict(), self.checkpoint_path)
        self.score_min = score

def kmax_pooling(x, dim, k):
    index = x.topk(k, dim=dim)[1].sort(dim=dim)[0]
    return x.gather(dim, index).squeeze(dim)

def avg_pooling(x, dim):
    return x.sum(dim=dim) / x.size(dim)

# 构建历史交互矩阵
def generate_rating_matrix_valid(user_seq, num_users, num_items):
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-2]:
            row.append(user_id)
            col.append(item)
            data.append(1)
    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items + 1))
    return rating_matrix

def generate_rating_matrix_test(user_seq, num_users, num_items):
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-1]:
            row.append(user_id)
            col.append(item)
            data.append(1)
    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items + 1))
    return rating_matrix

def get_user_seqs(data_file):
    lines = open(data_file).readlines()
    user_seq = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(" ", 1)
        items = items.split(" ")
        items = [int(item) for item in items]
        user_seq.append(items)
        item_set = item_set | set(items)
    max_item = max(item_set)
    num_users = len(lines)
    num_items = max_item + 2
    valid_rating_matrix = generate_rating_matrix_valid(user_seq, num_users, num_items)
    test_rating_matrix = generate_rating_matrix_test(user_seq, num_users, num_items)
    return user_seq, max_item, valid_rating_matrix, test_rating_matrix

def get_user_seqs_long(data_file):
    lines = open(data_file).readlines()
    user_seq = []
    long_sequence = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(" ", 1)
        items = items.split(" ")
        items = [int(item) for item in items]
        long_sequence.extend(items)
        user_seq.append(items)
        item_set = item_set | set(items)
    max_item = max(item_set)
    return user_seq, max_item, long_sequence

def get_user_seqs_and_sample(data_file, sample_file):
    lines = open(data_file).readlines()
    user_seq = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(" ", 1)
        items = items.split(" ")
        items = [int(item) for item in items]
        user_seq.append(items)
        item_set = item_set | set(items)
    max_item = max(item_set)
    lines = open(sample_file).readlines()
    sample_seq = []
    for line in lines:
        user, items = line.strip().split(" ", 1)
        items = items.split(" ")
        items = [int(item) for item in items]
        sample_seq.append(items)
    assert len(user_seq) == len(sample_seq)
    return user_seq, max_item, sample_seq

def get_item2attribute_json(data_file):
    item2attribute = json.loads(open(data_file).readline())
    attribute_set = set()
    for item, attributes in item2attribute.items():
        attribute_set = attribute_set | set(attributes)
    attribute_size = max(attribute_set)
    return item2attribute, attribute_size

def get_metric(pred_list, topk=10):
    NDCG = 0.0
    HIT = 0.0
    MRR = 0.0
    for rank in pred_list:
        MRR += 1.0 / (rank + 1.0)
        if rank < topk:
            NDCG += 1.0 / np.log2(rank + 2.0)
            HIT += 1.0
    return HIT / len(pred_list), NDCG / len(pred_list), MRR / len(pred_list)

def precision_at_k_per_sample(actual, predicted, topk):
    num_hits = 0
    for place in predicted:
        if place in actual:
            num_hits += 1
    return num_hits / (topk + 0.0)

def precision_at_k(actual, predicted, topk):
    sum_precision = 0.0
    num_users = len(predicted)
    for i in range(num_users):
        act_set = set(actual[i])
        pred_set = set(predicted[i][:topk])
        sum_precision += len(act_set & pred_set) / float(topk)
    return sum_precision / num_users

def recall_at_k(actual, predicted, topk):
    sum_recall = 0.0
    num_users = len(predicted)
    true_users = 0
    for i in range(num_users):
        act_set = set(actual[i])
        pred_set = set(predicted[i][:topk])
        if len(act_set) != 0:
            sum_recall += len(act_set & pred_set) / float(len(act_set))
            true_users += 1
    return sum_recall / true_users

def apk(actual, predicted, k=10):
    if len(predicted) > k:
        predicted = predicted[:k]
    score = 0.0
    num_hits = 0.0
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    if not actual:
        return 0.0
    return score / min(len(actual), k)

def mapk(actual, predicted, k=10):
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])

def ndcg_k(actual, predicted, topk):
    res = 0
    for user_id in range(len(actual)):
        k = min(topk, len(actual[user_id]))
        idcg = idcg_k(k)
        dcg_k = sum([int(predicted[user_id][j] in set(actual[user_id])) / math.log(j + 2, 2) for j in range(topk)])
        res += dcg_k / idcg
    return res / float(len(actual))

def idcg_k(k):
    res = sum([1.0 / math.log(i + 2, 2) for i in range(k)])
    if not res:
        return 1.0
    else:
        return res

def show_args_info(args):
    print(f"--------------------Configure Info:---------------------")
    for arg in vars(args):
        print(f"{arg:<30} : {getattr(args, arg):>35}")

def custom_collate_fn(batch):
    batch = [sample for sample in batch if sample is not None and all(x is not None for x in sample if isinstance(x, (list, tuple, dict, torch.Tensor)))]
    if not batch:
        raise ValueError("Empty batch after filtering None values")
    rec_batches = [sample[0] for sample in batch]
    cf_tensors_lists = [sample[1] for sample in batch]
    seq_class_labels = [sample[2] for sample in batch]
    rec_batch_collated = default_collate(rec_batches)
    seq_class_label_collated = default_collate(seq_class_labels)
    cf_tensors_collated = []
    for i in range(len(cf_tensors_lists[0])):
        cf_batch = [cf_tensors_list[i] for cf_tensors_list in cf_tensors_lists]
        cf_tensors_collated.append([default_collate([x[j] for x in cf_batch]) for j in range(len(cf_batch[0]))])
    return rec_batch_collated, cf_tensors_collated, seq_class_label_collated

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/home/zengjunchao/code/Agent4Rec/datasets/Beauty/full_data/", type=str)
    parser.add_argument("--output_dir", default="output/", type=str)
    parser.add_argument("--data_name", default="merged", type=str)  # train,test,valid拼接结果，方便读取
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--eval_id", default='None')
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")
    parser.add_argument("--training_data_ratio", default=1.0, type=float)
    parser.add_argument("--augment_type", default="random", type=str)
    parser.add_argument("--tao", type=float, default=0.2)
    parser.add_argument("--omega", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--n_views", default=2, type=int)
    parser.add_argument("--num_clusters", default="256", type=str)
    parser.add_argument("--seq_representation_type", default="mean", type=str)
    parser.add_argument("--de_noise", action="store_true")
    parser.add_argument("--model_name", default="SparseEnNet", type=str)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=1)
    parser.add_argument("--num_attention_heads", default=2, type=int)
    parser.add_argument("--hidden_act", default="gelu", type=str)
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", default=50, type=int)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--nip_weight", type=float, default=1.0)
    parser.add_argument("--nsl_weight", type=float, default=0.1)
    parser.add_argument("--discriminator_weight", type=float, default=0.1)
    parser.add_argument("--sel_weight", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    args = parser.parse_args()
    args.model_idx = datetime.now().strftime('%Y_%m_%d__%H_%M_%S')
    set_seed(args.seed)
    check_path(args.output_dir)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print("Using Cuda:", torch.cuda.is_available())
    args.data_file = args.data_dir + args.data_name + ".txt"
    user_seq, max_item, valid_rating_matrix, test_rating_matrix = get_user_seqs(args.data_file)
    args.item_size = max_item + 3   # 填充ID（0）、掩码ID（max_item + 1）、压缩ID（max_item + 2）
    args.mask_id = max_item + 1
    args.compress_id = max_item + 2
    args_str = f"{args.model_name}-{args.data_name}-{args.model_idx}"
    args.log_file = os.path.join(args.output_dir, args_str + ".txt")
    show_args_info(args)
    with open(args.log_file, "a") as f:
        f.write(str(args) + "\n")
    args.train_matrix = valid_rating_matrix
    checkpoint = args_str + ".pt"
    args.checkpoint_path = os.path.join(args.output_dir, checkpoint)
    # 聚类所使用的（kmeans）的训练样本
    cluster_dataset = RecWithContrastiveLearningDataset(
        args, user_seq[: int(len(user_seq) * args.training_data_ratio)], data_type="train"
    )
    cluster_sampler = SequentialSampler(cluster_dataset)
    cluster_dataloader = DataLoader(cluster_dataset, sampler=cluster_sampler, batch_size=args.batch_size, collate_fn=custom_collate_fn)
    # 训练所使用的样本
    train_dataset = RecWithContrastiveLearningDataset(
        args, user_seq[: int(len(user_seq) * args.training_data_ratio)], data_type="train"
    )
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, collate_fn=custom_collate_fn)
    eval_dataset = RecWithContrastiveLearningDataset(args, user_seq, data_type="valid")
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size)
    test_dataset = RecWithContrastiveLearningDataset(args, user_seq, data_type="test")
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)
    model = SASRecModel(args=args)
    trainer = SparseEnNetTrainer(model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, args)
    # 推理模式
    if args.do_eval:
        trainer.args.train_matrix = test_rating_matrix
        load = torch.load(args.checkpoint_path)
        trainer.model.load_state_dict(load)
        print(f"Load model from {args.checkpoint_path} for test!")
        scores, result_info, _ = trainer.test(0, full_sort=True)
    else:
        print(f"---------------Training-------------------")
        early_stopping = EarlyStopping(args.checkpoint_path, patience=10, verbose=True)
        for epoch in range(args.epochs):
            trainer.train(epoch)
            scores, _, scores_dict = trainer.valid(epoch, full_sort=True)
            early_stopping(np.array(scores), trainer.model)
            if early_stopping.early_stop:
                print("Early stopping")
                break
        trainer.args.train_matrix = test_rating_matrix
        print("---------------Testing-------------------")
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        scores, result_info, scores_dict = trainer.test(0, full_sort=True)
    print(args_str)
    print(result_info)
    with open(args.log_file, "a") as f:
        f.write(args_str + "\n")
        f.write(result_info + "\n")
    # 添加分析模块调用
    output_file = os.path.join(args.output_dir, 'test_results.json')
    save_test_results(trainer, 'SASRec', test_dataloader, trainer.device, num_items=args.item_size - 2, loss_type='ce', k=20, output_file=output_file)
    analyze_results(input_file=output_file, prob_threshold=0.1, normalize_probs=False)

# 添加 analysis.py 中的函数作为新模块
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def save_test_results(trainer, model_type, test_loader, device, adj=None, num_users=None, num_items=None, loss_type='bpr', k=10, output_file='test_results.json'):
    """
    保存测试结果，包括预测的 top-K 物品及其得分，以及每个用户的真实目标，仅保存真实物品在 top-K 预测中的用户结果。
    
    Args:
        model: 训练好的模型。
        model_type: str，模型类型，'LightGCN', 'GRU4Rec', 'SASRec', 'BERT4Rec' 之一。
        test_loader: 测试数据的 DataLoader。
        device: torch.device。
        adj: LightGCN 的邻接矩阵（如果适用）。
        num_users: int，用户数量（用于 LightGCN）。
        num_items: int，物品数量。
        loss_type: str，'bpr' 或 'ce'（用于 BERT4Rec, GRU4Rec, SASRec）。
        k: int，top-K 评估的 K 值。
        output_file: str，保存 JSON 文件的路径。
    
    Returns:
        None（结果保存到文件）。
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    trainer.model.eval()
    results = defaultdict(dict)
    with torch.no_grad():
        if model_type == 'SASRec':
            for batch in test_loader:
                user_ids, inputs, target_pos, target_neg, answers = batch[:5]
                inputs = inputs.to(device)
                recommend_output = trainer.model(inputs)
                recommend_output = recommend_output[:, -1, :]
                scores = trainer.predict_full(recommend_output)  # 修复：调用 trainer.predict_full
                scores = torch.softmax(scores, dim=1)
                top_scores, top_indices = torch.topk(scores, k, dim=1)
                top_indices = top_indices.cpu().numpy().astype(int)
                top_scores = top_scores.cpu().numpy().astype(float)
                for i in range(user_ids.size(0)):
                    u_id = int(user_ids[i].item())
                    true_item = int(answers[i].item())
                    pred_items = top_indices[i].tolist()
                    if true_item in pred_items:
                        preds = [(int(item_id), float(score)) for item_id, score in zip(top_indices[i], top_scores[i])]
                        results[u_id]['preds'] = preds
                        results[u_id]['true'] = true_item

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    logging.info(f'测试结果已保存至 {output_file}')

def analyze_results(input_file='test_results.json', prob_threshold=0.1, normalize_probs=False):
    """
    分析保存的测试结果：统计命中/未命中次数，并分析命中时的选中概率。
    
    Args:
        input_file: str，JSON 文件路径。
        prob_threshold: float，认为是“高”概率的阈值（例如 >10%）。
        normalize_probs: bool，如果为 True，则重新归一化每个用户的预测概率（尽管通常已归一化）。
    
    Returns:
        dict: 分析摘要。
    """
    if not os.path.exists(input_file):
        logging.error(f'文件未找到: {input_file}')
        return {}

    with open(input_file, 'r') as f:
        results = json.load(f)

    hits = 0
    misses = 0
    hit_probs = []
    high_prob_hits = 0
    total_users = len(results)

    for u_id, data in results.items():
        true_item = data['true']
        preds = data['preds']
        
        if normalize_probs:
            scores = np.array([p[1] for p in preds])
            scores /= scores.sum()
            preds = [(p[0], s) for p, s in zip(preds, scores)]
        
        pred_items = [p[0] for p in preds]
        if true_item in pred_items:
            hits += 1
            idx = pred_items.index(true_item)
            prob = preds[idx][1]
            hit_probs.append(prob)
            if prob > prob_threshold:
                high_prob_hits += 1
        else:
            misses += 1

    avg_hit_prob = np.mean(hit_probs) if hit_probs else 0
    std_hit_prob = np.std(hit_probs) if hit_probs else 0
    min_hit_prob = np.min(hit_probs) if hit_probs else 0
    max_hit_prob = np.max(hit_probs) if hit_probs else 0

    summary = {
        'total_users': total_users,
        'hits': hits,
        'misses': misses,
        'hit_rate': hits / total_users if total_users > 0 else 0,
        'avg_hit_prob': avg_hit_prob,
        'std_hit_prob': std_hit_prob,
        'min_hit_prob': min_hit_prob,
        'max_hit_prob': max_hit_prob,
        'high_prob_hits': high_prob_hits,
        'high_prob_hit_rate': high_prob_hits / hits if hits > 0 else 0,
        'prob_threshold': prob_threshold
    }

    logging.info(f'分析摘要:\n{json.dumps(summary, indent=4)}')
    return summary

main()