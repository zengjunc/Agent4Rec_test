import numpy as np
import math
import random
import os
import json
import pickle
from scipy.sparse import csr_matrix
import scipy.sparse as sp

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import copy
import logging
from collections import defaultdict, Counter

def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # some cudnn methods can be random even after fixing the seed
    # unless you tell it to be deterministic
    torch.backends.cudnn.deterministic = True

def load_data(file_path, is_target=False):
    user_sequences = defaultdict(list)
    if not os.path.exists(file_path):
        logging.error(f"文件不存在: {file_path}")
        return user_sequences
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            user_id = int(parts[0])
            if is_target:
                if len(parts) == 2:
                    user_sequences[user_id].append(int(parts[1]))
            else:
                items = [int(i) for i in parts[1:]]
                if len(items) >= 2:
                    user_sequences[user_id].extend(items)
    logging.info(f"从 {file_path} 加载 {len(user_sequences)} 个用户")
    return user_sequences

def check_leakage(train_sequences, valid_targets, test_targets):
    leakage = 0
    for user, tgt in valid_targets.items():
        if user in train_sequences and tgt[0] in train_sequences[user]:
            leakage += 1
    for user, tgt in test_targets.items():
        if user in train_sequences and tgt[0] in train_sequences[user]:
            leakage += 1
    if leakage > 0:
        logging.error(f"发现 {leakage} 个泄露样本，请修复数据划分")
        return True
    return False

def nCr(n, r):
    f = math.factorial
    return f(n) // f(r) // f(n - r)


def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"{path} created")

def build_vocab(train_sequences, valid_targets, test_targets, model_type):
    if model_type == 'LightGCN':
        user_set = set()
        item_set = set()
        item_counts = Counter()
        for user_id, seq in train_sequences.items():
            user_set.add(user_id)
            item_set.update(seq)
            item_counts.update(seq)
        for user_id, items in valid_targets.items():
            user_set.add(user_id)
            item_set.update(items)
        for user_id, items in test_targets.items():
            user_set.add(user_id)
            item_set.update(items)
        user_to_idx = {user: idx for idx, user in enumerate(sorted(user_set))}
        item_to_idx = {item: idx + len(user_set) for idx, item in enumerate(sorted(item_set))}
        num_users = len(user_to_idx)
        num_items = len(item_to_idx)
        num_nodes = num_users + num_items
        popularities = np.zeros(num_items)
        for item_id, count in item_counts.items():
            if item_id in item_to_idx:
                popularities[item_to_idx[item_id] - num_users] = count
        if popularities.sum() == 0:
            popularities = np.ones(num_items) / num_items
        else:
            popularities = popularities / popularities.sum()
        seq_lengths = [len(seq) for seq in train_sequences.values()]
        logging.info(f"用户数: {num_users}, 物品数: {num_items}, 总节点数: {num_nodes}")
        logging.info(f"序列长度统计: min={min(seq_lengths)}, max={max(seq_lengths)}, avg={np.mean(seq_lengths):.2f}")
        logging.info(f"流行度统计: min={popularities.min()}, max={popularities.max()}, mean={popularities.mean():.4f}")
        return user_to_idx, item_to_idx, num_users, num_items, num_nodes, popularities
    else:
        item_set = set()
        item_counts = Counter()
        for seq in [train_sequences, valid_targets, test_targets]:
            for items in seq.values():
                item_set.update(items)
                item_counts.update(items)
        item_to_idx = {item: idx + 1 for idx, item in enumerate(sorted(item_set))}
        num_items = len(item_to_idx)
        popularities = np.zeros(num_items)
        for item_id, count in item_counts.items():
            if item_id in item_to_idx:
                popularities[item_to_idx[item_id] - 1] = count
        if popularities.sum() == 0:
            popularities = np.ones(num_items) / num_items
        else:
            popularities = popularities / popularities.sum()
        seq_lengths = [len(seq) for seq in train_sequences.values()]
        logging.info(f"总物品数: {num_items}")
        logging.info(f"序列长度统计: min={min(seq_lengths)}, max={max(seq_lengths)}, avg={np.mean(seq_lengths):.2f}")
        logging.info(f"流行度统计: min={popularities.min()}, max={popularities.max()}, mean={popularities.mean():.4f}")
        return None, item_to_idx, None, num_items, None, popularities

def map_sequences(user_sequences, user_to_idx, item_to_idx, model_type):
    if model_type == 'LightGCN':
        mapped_users = {}
        mapped_targets = {}
        for raw_user_id, items in user_sequences.items():
            if raw_user_id in user_to_idx:
                mapped_users[raw_user_id] = user_to_idx[raw_user_id]
                mapped_items = [item_to_idx[item] for item in items if item in item_to_idx]
                if mapped_items:
                    mapped_targets[raw_user_id] = mapped_items
        return mapped_users, mapped_targets
    else:
        mapped = {}
        for user, seq in user_sequences.items():
            mapped_seq = [item_to_idx[i] for i in seq if i in item_to_idx]
            if not mapped_seq:
                print(f"[WARN] user {user} mapped empty! original seq: {seq[:10]}")
            mapped[user] = mapped_seq
        print(f"Total mapped users: {len(mapped)}, first user seq: {list(mapped.values())[0][:10] if mapped else 'None'}")
        return None, mapped

def build_graph(train_sequences, user_to_idx, item_to_idx, num_nodes, save_path='adj_matrix.npz'):
    if os.path.exists(save_path):
        adj = sp.load_npz(save_path)
        if adj.shape == (num_nodes, num_nodes):
            coo = adj.tocoo()
            indices = np.vstack((coo.row, coo.col))
            indices = torch.LongTensor(indices)
            values = torch.FloatTensor(coo.data)
            norm_adj = torch.sparse_coo_tensor(indices, values, coo.shape)
            return norm_adj
    row, col, data = [], [], []
    for user_id, items in train_sequences.items():
        u_idx = user_to_idx[user_id]
        for item in items:
            i_idx = item_to_idx[item]
            if u_idx >= num_nodes or i_idx >= num_nodes:
                logging.error(f"Invalid index: u_idx={u_idx}, i_idx={i_idx}, num_nodes={num_nodes}")
                continue
            row.append(u_idx)
            col.append(i_idx)
            data.append(1.0)
            row.append(i_idx)
            col.append(u_idx)
            data.append(1.0)
    logging.info(f"row min: {min(row)}, max: {max(row)}, col min: {min(col)}, max: {max(col)}")
    adj_scipy = csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    adj_tilde = adj_scipy + sp.eye(adj_scipy.shape[0])
    rowsum = np.array(adj_tilde.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj_scipy = d_mat_inv_sqrt.dot(adj_tilde).dot(d_mat_inv_sqrt)
    sp.save_npz(save_path, norm_adj_scipy)
    coo = norm_adj_scipy.tocoo()
    indices = np.vstack((coo.row, coo.col))
    indices = torch.LongTensor(indices)
    values = torch.FloatTensor(coo.data)
    norm_adj = torch.sparse_coo_tensor(indices, values, coo.shape)
    return norm_adj

# def neg_sample(item_set, item_size):  # 前闭后闭
#     item = random.randint(1, item_size - 1)
#     while item in item_set:
#         item = random.randint(1, item_size - 1)
#     return item

def neg_sample(item_set, item_size, popularities=None):
    if popularities is None:
        candidate_items = list(set(range(1, item_size + 1)) - item_set)
        if not candidate_items:
            logging.warning(f"无法生成负样本，item_set 覆盖所有物品，返回随机样本")
            return random.randint(1, item_size)
        return random.choice(candidate_items)
    candidate_items = np.array(list(set(range(1, item_size + 1)) - item_set))
    if len(candidate_items) == 0:
        logging.warning(f"无法生成负样本，item_set 覆盖所有物品，返回随机样本")
        return random.randint(1, item_size)
    candidate_indices = candidate_items - 1
    candidate_probs = popularities[candidate_indices]
    candidate_probs = candidate_probs / candidate_probs.sum()
    selected_idx = np.random.choice(len(candidate_items), p=candidate_probs)
    return candidate_items[selected_idx]

def generate_rating_matrix_valid(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-2]:  # 除去最后两个
            row.append(user_id)
            col.append(item)
            data.append(1)

    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items + 1))  # sparse matrix，max_item + 3

    return rating_matrix


def generate_rating_matrix_test(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-1]:  # 除去最后一个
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
    max_item = max(item_set) # 最大的物品id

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
        long_sequence.extend(items)  # 后面的都是采的负例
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
    attribute_size = max(attribute_set)  # 331
    return item2attribute, attribute_size









