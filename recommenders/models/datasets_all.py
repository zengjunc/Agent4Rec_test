import torch
from torch.utils.data import Dataset
import numpy as np
import logging
import random
from utils_all import neg_sample

class LightGCNDataset(Dataset):
    def __init__(self, users_map, targets_map, num_items, num_nodes, num_users, data_type='train', popularities=None):
        self.data = []
        self.num_items = num_items
        self.num_nodes = num_nodes
        self.num_users = num_users
        self.data_type = data_type
        self.popularities = popularities
        for raw_user_id, target in targets_map.items():
            if raw_user_id in users_map and target:
                user_idx = users_map[raw_user_id]
                if self.data_type == 'train':
                    for pos_item_idx in target:
                        self.data.append((user_idx, pos_item_idx))
                else:
                    self.data.append((user_idx, target[0]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        user_idx, pos_item_idx = self.data[idx]
        neg_item_idx = pos_item_idx
        while neg_item_idx == pos_item_idx:
            local_neg = random.randint(0, self.num_items - 1)
            neg_item_idx = local_neg + self.num_users
        return torch.tensor(user_idx), torch.tensor(pos_item_idx), torch.tensor(neg_item_idx)

class SeqDataset(Dataset):
    def __init__(self, user_sequences, targets, num_items, max_seq_length=20, data_type='train', popularities=None):
        self.user_sequences = user_sequences
        self.targets = targets
        self.num_items = num_items
        self.max_seq_length = max_seq_length
        self.data_type = data_type
        self.popularities = popularities
        self.data = []
        for user_id in user_sequences:
            if user_id not in targets or len(user_sequences[user_id]) < 2:
                logging.debug(f"跳过用户 {user_id}：目标不存在或序列长度 < 2")
                continue
            if data_type == 'train':
                items = user_sequences[user_id]
                # for i in range(1, len(items)):
                #     self.data.append((user_id, items[:i], items[i]))

                # 完全序列输入
                self.data.append((user_id, items[:-1], items[1:]))
            else:
                self.data.append((user_id, user_sequences[user_id], targets[user_id][0]))
        logging.info(f"{data_type} 数据集包含 {len(self.data)} 个样本")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # user_id, input_ids, answer = self.data[idx]
        # input_ids = [i for i in input_ids if 1 <= i <= self.num_items]
        # if len(input_ids) == 0:
        #     logging.debug(f"用户 {user_id} 的 input_ids 过滤后为空，data_type={self.data_type}")
        #     input_ids = [0]
        #     answer = 0
        # if len(input_ids) > self.max_seq_length:
        #     input_ids = input_ids[-self.max_seq_length:]
        # pad_len = self.max_seq_length - len(input_ids)
        # input_ids = input_ids + [0] * pad_len
        # return (
        #     torch.tensor(user_id, dtype=torch.long),
        #     torch.tensor(input_ids, dtype=torch.long),
        #     torch.tensor([answer], dtype=torch.long)
        # )


        # 序列输入，而不是直接分段
        user_id, input_ids, answer = self.data[idx]
        input_ids = [i for i in input_ids if 1 <= i <= self.num_items]
        if len(input_ids) == 0:
            logging.debug(f"用户 {user_id} 的 input_ids 过滤后为空，data_type={self.data_type}")
            input_ids = [0]
            answer = 0 if self.data_type != 'train' else [0]
        if len(input_ids) > self.max_seq_length:
            input_ids = input_ids[-self.max_seq_length:]
        pad_len = self.max_seq_length - len(input_ids)
        input_ids = input_ids + [0] * pad_len
        if self.data_type == 'train':
            answer = answer + [0] * pad_len  # train 时 answer 是目标序列，填充
        else:
            answer = [answer]  # 非 train 时 answer 是单个值，转为列表
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(answer, dtype=torch.long)
        )

class BERT4RecDataset(Dataset):
    def __init__(self, user_sequences, target_items, num_items, max_seq_length=20, mask_ratio=0.3, data_type='train', popularities=None, loss_type='ce'):
        self.user_sequences = user_sequences
        self.target_items = target_items
        self.num_items = num_items
        self.max_seq_length = max_seq_length
        self.mask_ratio = mask_ratio
        self.mask_token = num_items + 1
        self.data_type = data_type
        self.popularities = popularities
        self.loss_type = loss_type
        self.data = []
        for user_id in user_sequences:
            if user_id not in target_items or len(user_sequences[user_id]) < 2:
                logging.debug(f"跳过用户 {user_id}：目标不存在或序列长度 < 2")
                continue
            self.data.append(user_id)
        logging.info(f"{data_type} 数据集包含 {len(self.data)} 个用户")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        user_id = self.data[idx]
        items = self.user_sequences[user_id]
        seq_set = set(items)
        target = self.target_items[user_id][0]
        input_ids = [i for i in items if 1 <= i <= self.num_items]
        if len(input_ids) == 0:
            logging.debug(f"用户 {user_id} 的 input_ids 过滤后为空，data_type={self.data_type}")
            input_ids = [0]
            pos_items = [0]
            masked_index = [0]
            answer = [0]
            input_ids += [0] * (self.max_seq_length - 1)
            if self.loss_type == 'bpr':
                neg_items = [0]
                return (
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(pos_items, dtype=torch.long),
                    torch.tensor(neg_items, dtype=torch.long),
                    torch.tensor(masked_index, dtype=torch.long),
                    torch.tensor(answer, dtype=torch.long)
                )
            else:
                return (
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(pos_items, dtype=torch.long),
                    torch.tensor(masked_index, dtype=torch.long),
                    torch.tensor(answer, dtype=torch.long)
                )
        if self.data_type == 'train':
            if len(input_ids) > self.max_seq_length:
                input_ids = input_ids[-self.max_seq_length:]
            length = len(input_ids)
            num_mask = max(1, min(int(self.mask_ratio * length), length-1))
            masked_index = np.random.choice(length, num_mask, replace=False).tolist()
            pos_items = [input_ids[i] for i in masked_index]
            for i in masked_index:
                r = np.random.random()
                if r < 0.8:
                    input_ids[i] = self.mask_token
                elif r < 0.9:
                    input_ids[i] = np.random.randint(1, self.num_items + 1)
            answer = [0]
        else:
            if len(input_ids) > self.max_seq_length - 1:
                input_ids = input_ids[-(self.max_seq_length - 1):]
            masked_index = [len(input_ids)]
            input_ids.append(self.mask_token)
            pos_items = [target]
            answer = [target]
        pad_len = self.max_seq_length - len(input_ids)
        input_ids += [0] * pad_len
        num_mask = len(masked_index)
        pos_items += [0] * (num_mask - len(pos_items))
        masked_index += [0] * (num_mask - len(masked_index))
        if any(i > self.num_items + 1 for i in input_ids):
            logging.error(f"用户 {user_id} 的 input_ids 包含无效值: {input_ids}")
        if any(i > self.num_items for i in pos_items if i != 0):
            logging.error(f"用户 {user_id} 的 pos_items 无效: pos={pos_items}")
        if self.loss_type == 'bpr':
            neg_items = [neg_sample(seq_set, self.num_items, self.popularities) for _ in range(len(pos_items))]
            neg_items += [0] * (num_mask - len(neg_items))
            if any(i > self.num_items for i in neg_items if i != 0):
                logging.error(f"用户 {user_id} 的 neg_items 无效: neg={neg_items}")
            return (
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(pos_items, dtype=torch.long),
                torch.tensor(neg_items, dtype=torch.long),
                torch.tensor(masked_index, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long)
            )
        else:
            return (
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(pos_items, dtype=torch.long),
                torch.tensor(masked_index, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long)
            )

def lightgcn_collate(batch):
    users, pos_items, neg_items = zip(*batch)
    return torch.stack(users), torch.stack(pos_items), torch.stack(neg_items)

def seq_collate(batch):
    user_ids, inputs, answers = zip(*batch)
    user_ids = torch.stack(user_ids)
    inputs = torch.stack(inputs)
    answers = torch.stack(answers)
    lengths = torch.tensor([torch.sum(inp != 0) for inp in inputs])
    lengths = torch.clamp(lengths, min=1)
    return user_ids, inputs, answers, lengths

def bert4rec_collate(batch, loss_type='ce'):
    if loss_type == 'bpr':
        inputs, pos_items, neg_items, masked_indices, answers = zip(*batch)
        max_mask_len = max(len(m) for m in masked_indices)
        padded_pos = torch.zeros(len(batch), max_mask_len, dtype=torch.long)
        padded_neg = torch.zeros(len(batch), max_mask_len, dtype=torch.long)
        padded_masked = torch.zeros(len(batch), max_mask_len, dtype=torch.long)
        for i in range(len(batch)):
            m_len = len(masked_indices[i])
            padded_pos[i, :m_len] = pos_items[i][:m_len]
            padded_neg[i, :m_len] = neg_items[i][:m_len]
            padded_masked[i, :m_len] = masked_indices[i][:m_len]
        inputs = torch.stack(inputs)
        answers = torch.stack(answers)
        lengths = torch.tensor([torch.sum(inp != 0) for inp in inputs])
        lengths = torch.clamp(lengths, min=1)
        return inputs, padded_pos, padded_neg, padded_masked, answers, lengths
    else:
        inputs, pos_items, masked_indices, answers = zip(*batch)
        max_mask_len = max(len(m) for m in masked_indices)
        padded_pos = torch.zeros(len(batch), max_mask_len, dtype=torch.long)
        padded_masked = torch.zeros(len(batch), max_mask_len, dtype=torch.long)
        for i in range(len(batch)):
            m_len = len(masked_indices[i])
            padded_pos[i, :m_len] = pos_items[i][:m_len]
            padded_masked[i, :m_len] = masked_indices[i][:m_len]
        inputs = torch.stack(inputs)
        answers = torch.stack(answers)
        lengths = torch.tensor([torch.sum(inp != 0) for inp in inputs])
        lengths = torch.clamp(lengths, min=1)
        return inputs, padded_pos, padded_masked, answers, lengths