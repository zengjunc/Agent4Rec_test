import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import logging
from datasets_all import LightGCNDataset, SeqDataset, BERT4RecDataset, \
    lightgcn_collate, seq_collate, bert4rec_collate
from utils_all import load_data, check_leakage, build_vocab, map_sequences, \
    build_graph, neg_sample
import numpy as np
import sys
import json

# ================== 模型模块 ==================
class LightGCN(nn.Module):
    def __init__(self, num_nodes, embedding_dim=64, n_layers=3):
        super(LightGCN, self).__init__()
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.n_layers = n_layers

    def forward(self, adj):
        emb = self.embedding.weight
        logging.debug(f"adj shape: {adj.shape}, emb shape: {emb.shape}")
        all_emb = [emb]
        for _ in range(self.n_layers):
            emb = torch.sparse.mm(adj, emb)
            all_emb.append(emb)
        # 均值版本
        # final_emb = torch.mean(torch.stack(all_emb), dim=0)
        # return final_emb
        # 加权版本，论文原版
        weights = torch.tensor([1.0 / (k + 1) for k in range(len(all_emb))], device=emb.device)
        final_emb = torch.sum(torch.stack(all_emb) * weights.view(-1, 1, 1), dim=0)
        return final_emb

class GRU4Rec(nn.Module):
    def __init__(self, num_items, embedding_dim=128, hidden_dim=128, num_layers=2):
        super(GRU4Rec, self).__init__()
        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items + 1)
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        hidden = hidden[-1]
        out = self.fc(hidden)
        return out

class FeedForward(nn.Module):
    def __init__(self, hidden_size, inner_size, hidden_dropout_prob, hidden_act):
        super(FeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act = nn.GELU() if hidden_act == 'gelu' else nn.ReLU()
        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, input_tensor):
        x = self.dense_1(input_tensor)
        x = self.intermediate_act(x)
        x = self.dense_2(x)
        x = self.dropout(x)
        return x

class BERT4RecTransformerLayer(nn.Module):
    def __init__(self, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps):
        super(BERT4RecTransformerLayer, self).__init__()
        self.multi_head_attention = nn.MultiheadAttention(hidden_size, n_heads, dropout=attn_dropout_prob, batch_first=True)
        self.feed_forward = FeedForward(hidden_size, inner_size, hidden_dropout_prob, hidden_act)
        self.layer_norm_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.layer_norm_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(hidden_dropout_prob)
        self.dropout2 = nn.Dropout(hidden_dropout_prob)
        for param in self.multi_head_attention.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.normal_(param, std=0.01)

    def forward(self, hidden_states, attention_mask, key_padding_mask=None):
        residual = hidden_states
        x = self.layer_norm_1(hidden_states)
        attn_output, _ = self.multi_head_attention(x, x, x, attn_mask=attention_mask, key_padding_mask=key_padding_mask)
        if torch.isnan(attn_output).any() or torch.isinf(attn_output).any():
            logging.error(f"multi_head_attention 输出包含 NaN 或 Inf: min={attn_output.min().item()}, max={attn_output.max().item()}")
        x = residual + self.dropout1(attn_output)
        residual = x
        x = self.layer_norm_2(x)
        x = self.feed_forward(x)
        if torch.isnan(x).any() or torch.isinf(x).any():
            logging.error(f"feed_forward 输出包含 NaN 或 Inf: min={x.min().item()}, max={x.max().item()}")
        x = residual + self.dropout2(x)
        return x

class BERT4RecTransformerEncoder(nn.Module):
    def __init__(self, n_layers, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps):
        super(BERT4RecTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([BERT4RecTransformerLayer(n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps) for _ in range(n_layers)])

    def forward(self, hidden_states, attention_mask, key_padding_mask=None):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, key_padding_mask)
        return hidden_states

class BERT4Rec(nn.Module):
    def __init__(self, num_items, max_seq_length=20, hidden_size=256, inner_size=1024, n_layers=4, n_heads=4, hidden_dropout_prob=0.2, attn_dropout_prob=0.2, hidden_act='gelu', layer_norm_eps=1e-12):
        super(BERT4Rec, self).__init__()
        self.item_embedding = nn.Embedding(num_items + 2, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_length, hidden_size)
        self.trm_encoder = BERT4RecTransformerEncoder(n_layers, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.output_ffn = nn.Linear(hidden_size, hidden_size)
        self.output_gelu = nn.GELU()
        self.output_ln = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.output_bias = nn.Parameter(torch.zeros(num_items + 1))  # bias for 0 to num_items
        self.mask_token = num_items + 1
        self.num_items = num_items
        self.max_seq_length = max_seq_length
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.position_embedding.weight)
        nn.init.zeros_(self.item_embedding.weight[0])
        for param in self.trm_encoder.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.normal_(param, std=0.01)

    def get_attention_mask(self, item_seq):
        seq_len = item_seq.size(1)
        # 允许任意位置的注意力（双向）
        mask = torch.zeros((seq_len, seq_len), device=item_seq.device).bool()
        return mask
        # retrun None

    def get_key_padding_mask(self, item_seq):
        return (item_seq == 0)

    def forward(self, item_seq):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
        if (item_seq >= self.num_items + 2).any() or (item_seq < 0).any():
            logging.error(f"无效 item_seq: min={item_seq.min().item()}, max={item_seq.max().item()}")
        item_emb = self.item_embedding(item_seq)
        position_emb = self.position_embedding(position_ids)
        input_emb = item_emb + position_emb
        if torch.isnan(input_emb).any() or torch.isinf(input_emb).any():
            logging.error(f"input_emb 包含 NaN 或 Inf: min={input_emb.min().item()}, max={input_emb.max().item()}")
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)
        attention_mask = self.get_attention_mask(item_seq)
        key_padding_mask = self.get_key_padding_mask(item_seq)
        output = self.trm_encoder(input_emb, attention_mask, key_padding_mask)
        if torch.isnan(output).any() or torch.isinf(output).any():
            logging.error(f"trm_encoder 输出包含 NaN 或 Inf: min={output.min().item()}, max={output.max().item()}")
        output = self.output_ffn(output)
        output = self.output_gelu(output)
        output = self.output_ln(output)
        return output

class SASRecTransformerLayer(nn.Module):
    def __init__(self, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps):
        super(SASRecTransformerLayer, self).__init__()
        self.multi_head_attention = nn.MultiheadAttention(hidden_size, n_heads, dropout=attn_dropout_prob, batch_first=True)
        self.feed_forward = FeedForward(hidden_size, inner_size, hidden_dropout_prob, hidden_act)
        self.layer_norm_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.layer_norm_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(hidden_dropout_prob)
        self.dropout2 = nn.Dropout(hidden_dropout_prob)

    def forward(self, hidden_states, attention_mask, key_padding_mask=None):
        residual = hidden_states
        x = self.layer_norm_1(hidden_states)
        attn_output, _ = self.multi_head_attention(x, x, x, attn_mask=attention_mask, key_padding_mask=key_padding_mask)
        x = residual + self.dropout1(attn_output)
        residual = x
        x = self.layer_norm_2(x)
        x = self.feed_forward(x)
        x = residual + self.dropout2(x)
        return x

class SASRecTransformerEncoder(nn.Module):
    def __init__(self, n_layers, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps):
        super(SASRecTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([SASRecTransformerLayer(n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps) for _ in range(n_layers)])

    def forward(self, hidden_states, attention_mask, key_padding_mask=None):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, key_padding_mask)
        return hidden_states

class SASRec(nn.Module):
    def __init__(self, num_items, max_seq_length=20, hidden_size=64, inner_size=256, n_layers=2, n_heads=4, hidden_dropout_prob=0.2, attn_dropout_prob=0.2, hidden_act='gelu', layer_norm_eps=1e-12):
        super(SASRec, self).__init__()
        self.item_embedding = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_length, hidden_size)
        self.trm_encoder = SASRecTransformerEncoder(n_layers, n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.output_bias = nn.Parameter(torch.zeros(num_items + 1))  # Added for consistency with CE loss
        self.max_seq_length = max_seq_length
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def get_attention_mask(self, item_seq):
        seq_len = item_seq.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=item_seq.device), diagonal=1).bool()
        return mask

    def get_key_padding_mask(self, item_seq):
        return (item_seq == 0)

    def forward(self, item_seq, item_seq_len):
        if item_seq.size(1) > self.max_seq_length:
            item_seq = item_seq[:, -self.max_seq_length:]
            item_seq_len = torch.min(item_seq_len, torch.tensor(self.max_seq_length, device=item_seq_len.device))
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
        item_emb = self.item_embedding(item_seq)
        position_emb = self.position_embedding(position_ids)
        input_emb = item_emb + position_emb
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)
        attention_mask = self.get_attention_mask(item_seq)
        key_padding_mask = self.get_key_padding_mask(item_seq)
        output = self.trm_encoder(input_emb, attention_mask, key_padding_mask)
        last_hidden = output[torch.arange(output.size(0)), item_seq_len - 1]
        return last_hidden

# ================== 损失计算模块 (独立设计，便于切换) ==================
def bpr_loss(pos_scores, neg_scores):
    """BPR loss function."""
    diff = pos_scores - neg_scores
    diff = torch.clamp(diff, min=-80.0, max=80.0)
    return -torch.mean(torch.log(torch.sigmoid(diff) + 1e-10))

def compute_bpr_scores(model, hidden, items):
    """Compute scores for BPR (with optional bias)."""
    if isinstance(model, GRU4Rec):
        scores = hidden.gather(1, items.unsqueeze(1)).squeeze(1)
    else:
        emb = model.item_embedding(items)
        scores = (hidden * emb).sum(-1)
        if hasattr(model, 'output_bias'):
            scores += model.output_bias[items]
    return scores

def compute_ce_scores(model, hidden):
    """Compute logits for CE loss (item indices 1 to num_items)."""
    if isinstance(model, GRU4Rec):
        scores = hidden[:, 1:]
    else:
        item_emb = model.item_embedding.weight[1:]
        bias = model.output_bias[1:] if hasattr(model, 'output_bias') else torch.zeros(item_emb.size(0), device=hidden.device)
        scores = hidden @ item_emb.t() + bias
    return scores

# ================== 评估模块 ==================
def lightgcn_evaluate(model, dataloader, device, adj, num_users, k=10):
    model.eval()
    recalls, ndcgs = [], []
    with torch.no_grad():
        embeddings = model(adj)
        user_emb = embeddings[:num_users]
        item_emb = embeddings[num_users:]
        for user, pos_item, _ in dataloader:
            user, pos_item = user.to(device), pos_item.to(device)
            user_hidden = user_emb[user]
            scores = user_hidden @ item_emb.t()
            _, topk_indices = torch.topk(scores, k, dim=1)
            local_pos_item = pos_item - num_users
            for i in range(local_pos_item.size(0)):
                gt_local = local_pos_item[i].item()
                topk = topk_indices[i].tolist()
                if gt_local in topk:
                    recalls.append(1)
                    rank = topk.index(gt_local) + 1
                    ndcgs.append(1.0 / math.log2(rank + 1))
                else:
                    recalls.append(0)
                    ndcgs.append(0)
    return np.mean(recalls), np.mean(ndcgs)

def seq_evaluate(model, dataloader, device, k=10):
    model.eval()
    recalls, ndcgs = [], []
    with torch.no_grad():
        for user_ids, inputs, answers, lengths in dataloader:
            inputs, answers, lengths = inputs.to(device), answers.to(device), lengths.to(device)
            hidden = model(inputs, lengths)
            scores = compute_ce_scores(model, hidden)
            _, topk_indices = torch.topk(scores, k, dim=1)
            topk_indices += 1  # Adjust to 1-based item indices
            for i in range(answers.size(0)):
                gt = answers[i, 0].item()
                topk = topk_indices[i].tolist()
                if gt in topk:
                    recalls.append(1)
                    rank = topk.index(gt) + 1
                    ndcgs.append(1.0 / math.log2(rank + 1))
                else:
                    recalls.append(0)
                    ndcgs.append(0)
    return np.mean(recalls), np.mean(ndcgs)

def bert4rec_evaluate(model, dataloader, device, k=10, loss_type='ce'):
    model.eval()
    total_recall = 0
    total_ndcg = 0
    count = 0
    with torch.no_grad():
        for batch in dataloader:
            if loss_type == 'bpr':
                inputs, pos_items, neg_items, masked_indices, answers, lengths = batch
            else:
                inputs, pos_items, masked_indices, answers, lengths = batch
            inputs = inputs.to(device)
            pos_items = pos_items.to(device)
            masked_indices = masked_indices.to(device)
            answers = answers.to(device)
            lengths = lengths.to(device)
            seq_output = model(inputs)
            B, M = masked_indices.shape
            seq_output_masked = seq_output.gather(1, masked_indices.unsqueeze(-1).expand(B, M, seq_output.size(-1)))
            test_item_emb = model.item_embedding.weight[1:model.num_items+1]
            bias = model.output_bias[1:model.num_items+1]
            scores = torch.matmul(seq_output_masked, test_item_emb.t()) + bias  # [B, M, num_items]
            if torch.isnan(scores).any() or torch.isinf(scores).any():
                logging.error(f"scores 包含 NaN 或 Inf: min={scores.min().item()}, max={scores.max().item()}")
            for b in range(B):
                valid_mask = (pos_items[b] > 0)
                pos = pos_items[b][valid_mask].cpu()
                if len(pos) == 0:
                    logging.warning(f"Empty pos_items for batch {b}, skipping")
                    continue
                score = scores[b, valid_mask]  # [M_valid, num_items]
                _, indices = torch.topk(score, k=k, dim=-1)  # [M_valid, k]
                indices = indices.cpu().numpy().flatten() + 1  # 展平为一维，恢复1-based索引
                pos_set = set(pos.numpy())  # pos_items 已确保>0
                logging.debug(f"Batch {b}: pos_set={pos_set}, indices={indices}")
                hits = [1 if idx in pos_set else 0 for idx in indices]
                recall = sum(hits) / len(pos_set) if len(pos_set) > 0 else 0
                ndcg = 0
                for i, hit in enumerate(hits):
                    if hit:
                        ndcg += 1 / np.log2(i + 2)
                total_recall += recall
                total_ndcg += ndcg
                count += 1
    return total_recall / count if count > 0 else 0, total_ndcg / count if count > 0 else 0

# 要在ce_loss加载后导入
from analysis import save_test_results, analyze_results

# ================== 训练函数 ==================
def train_model(model_type, device_id=0, loss_type='bpr'):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    base_path = '/home/zengjunchao/code/Agent4Rec/datasets/Beauty/full_data'
    train_sequences = load_data(f'{base_path}/train.txt')
    valid_targets = load_data(f'{base_path}/valid.txt', is_target=True)
    test_targets = load_data(f'{base_path}/test.txt', is_target=True)

    # 检查数据泄露
    if check_leakage(train_sequences, valid_targets, test_targets):
        return

    user_to_idx, item_to_idx, num_users, num_items, num_nodes, popularities = build_vocab(train_sequences, valid_targets, test_targets, model_type)
    train_users, train_targets = map_sequences(train_sequences, user_to_idx, item_to_idx, model_type)
    _, valid_targets = map_sequences(valid_targets, user_to_idx, item_to_idx, model_type)
    _, test_targets = map_sequences(test_targets, user_to_idx, item_to_idx, model_type)
    popularities = None

    valid_sequences = {u: s.copy() for u, s in train_targets.items()}
    test_sequences = {u: s.copy() for u, s in train_targets.items()}
    for u in valid_targets:
        if u in test_sequences:
            test_sequences[u] = test_sequences[u] + valid_targets[u]
        else:
            test_sequences[u] = valid_targets[u].copy()

    valid_items = set(item for u in valid_targets for item in valid_targets[u])
    test_items = set(item for u in test_targets for item in test_targets[u])
    overlap = valid_items.intersection(test_items)
    logging.info(f"Valid-Test item 重叠: {len(overlap)}/{len(test_items)} ({len(overlap)/len(test_items)*100:.2f}%)")
    # Valid-Test item 重叠: 5756/7863 (73.20%) 重叠率太高了，容易导致评估不准确

    adj = None
    if model_type == 'LightGCN':
        adj = build_graph(train_sequences, user_to_idx, item_to_idx, num_nodes)
        adj = adj.to(f'cuda:{device_id}')
        train_dataset = LightGCNDataset(train_users, train_targets, num_items, num_nodes, num_users, data_type='train', popularities=popularities)
        valid_dataset = LightGCNDataset(train_users, valid_targets, num_items, num_nodes, num_users, data_type='valid', popularities=popularities)
        test_dataset = LightGCNDataset(train_users, test_targets, num_items, num_nodes, num_users, data_type='test', popularities=popularities)
        collate = lightgcn_collate
    elif model_type in ['GRU4Rec', 'SASRec']:
        train_dataset = SeqDataset(train_targets, train_targets, num_items, data_type='train', popularities=popularities)
        valid_dataset = SeqDataset(valid_sequences, valid_targets, num_items, data_type='valid', popularities=popularities)
        test_dataset = SeqDataset(test_sequences, test_targets, num_items, data_type='test', popularities=popularities)
        collate = seq_collate
    elif model_type == 'BERT4Rec':
        train_dataset = BERT4RecDataset(train_targets, train_targets, num_items, data_type='train', popularities=popularities, loss_type=loss_type)
        valid_dataset = BERT4RecDataset(valid_sequences, valid_targets, num_items, data_type='valid', popularities=popularities, loss_type=loss_type)
        test_dataset = BERT4RecDataset(test_sequences, test_targets, num_items, data_type='test', popularities=popularities, loss_type=loss_type)
        collate = lambda batch: bert4rec_collate(batch, loss_type=loss_type)

    batch_size = 256
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)

    device = torch.device(f'cuda:{device_id}')
    if model_type == 'LightGCN':
        model = LightGCN(num_nodes, embedding_dim=32, n_layers=3).to(device)
    elif model_type == 'GRU4Rec':
        model = GRU4Rec(num_items, embedding_dim=64, hidden_dim=64).to(device)
    elif model_type == 'BERT4Rec':
        model = BERT4Rec(num_items).to(device)
    elif model_type == 'SASRec':
        model = SASRec(num_items).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    num_epochs = 100
    patience = 10
    best_ndcg = 0.0
    no_improve_count = 0
    topk_list = [5, 10]
    best_model_path = f'/home/zengjunchao/code/Agent4Rec/recommenders/models/output/{model_type}/best_{model_type}_{loss_type}.pth'

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            if model_type == 'LightGCN':
                user, pos_item, neg_item = batch
                user, pos_item, neg_item = user.to(device), pos_item.to(device), neg_item.to(device)
                optimizer.zero_grad()
                embeddings = model(adj)
                user_emb = embeddings[user]
                pos_emb = embeddings[pos_item]
                neg_emb = embeddings[neg_item]
                pos_scores = (user_emb * pos_emb).sum(-1)
                neg_scores = (user_emb * neg_emb).sum(-1)
                loss = bpr_loss(pos_scores, neg_scores)
            elif model_type == 'BERT4Rec':
                if loss_type == 'ce':
                    inputs, pos_items, masked_indices, answers, lengths = batch
                else:
                    inputs, pos_items, neg_items, masked_indices, answers, lengths = batch
                inputs, pos_items, masked_indices, answers, lengths = (
                    inputs.to(device), pos_items.to(device), masked_indices.to(device), answers.to(device), lengths.to(device)
                )
                if loss_type == 'bpr':
                    neg_items = neg_items.to(device)
                if (inputs < 0).any() or (inputs > model.num_items + 1).any():
                    logging.error(f"Batch {batch_idx}: invalid inputs min={inputs.min()}, max={inputs.max()}")
                    continue
                optimizer.zero_grad()
                seq_output = model(inputs)
                B, M = masked_indices.shape
                seq_output_masked = seq_output.gather(1, masked_indices.unsqueeze(-1).expand(B, M, seq_output.size(-1)))
                test_item_emb = model.item_embedding.weight[1:model.num_items+1]
                bias = model.output_bias[1:model.num_items+1]
                if loss_type == 'ce':
                    logits = torch.matmul(seq_output_masked, test_item_emb.t()) + bias
                    logits = logits.view(-1, model.num_items)
                    targets = pos_items.view(-1).clone()
                    valid_mask = (targets > 0)
                    targets[valid_mask] -= 1
                    targets[~valid_mask] = -100
                    if (targets < -100).any() or (targets >= model.num_items).any():
                        logging.error(f"Batch {batch_idx}: invalid targets min={targets.min()}, max={targets.max()}")
                        continue
                    if torch.isnan(logits).any() or torch.isinf(logits).any():
                        logging.error(f"Batch {batch_idx}, logits contains NaN or Inf")
                        logits = torch.clamp(logits, -1e4, 1e4)
                    loss = criterion(logits, targets)
                else:  # bpr
                    pos_emb = model.item_embedding(pos_items)
                    neg_emb = model.item_embedding(neg_items)
                    pos_scores = (seq_output_masked * pos_emb).sum(-1) + model.output_bias[pos_items]
                    neg_scores = (seq_output_masked * neg_emb).sum(-1) + model.output_bias[neg_items]
                    loss = bpr_loss(pos_scores, neg_scores)
            # else:  # GRU4Rec or SASRec
            #     user_ids, inputs, answers, lengths = batch
            #     inputs, answers, lengths = inputs.to(device), answers.to(device), lengths.to(device)
            #     optimizer.zero_grad()
            #     hidden = model(inputs, lengths)
            #     pos_items_single = answers[:, 0].clamp(1, num_items)
            #     if loss_type == 'bpr':
            #         neg_items_single = torch.tensor(
            #             [neg_sample(set(inputs[i][inputs[i] != 0].cpu().numpy()), num_items, popularities) for i in range(inputs.size(0))],
            #             dtype=torch.long, device=device
            #         )
            #         pos_scores = compute_bpr_scores(model, hidden, pos_items_single)
            #         neg_scores = compute_bpr_scores(model, hidden, neg_items_single)
            #         loss = bpr_loss(pos_scores, neg_scores)
            #     else:  # ce
            #         scores = compute_ce_scores(model, hidden)
            #         target = pos_items_single - 1 if not isinstance(model, GRU4Rec) else pos_items_single
            #         loss = criterion(scores, target)
            # 用来跑抑制过拟合的SASRec的
            elif model_type in ['GRU4Rec', 'SASRec']:
                user_ids, inputs, answers, lengths = batch
                inputs, answers, lengths = inputs.to(device), answers.to(device), lengths.to(device)
                optimizer.zero_grad()
                if model_type == 'SASRec':
                    output = model.trm_encoder(model.item_embedding(inputs) + model.position_embedding(
                        torch.arange(inputs.size(1), device=inputs.device).unsqueeze(0).expand_as(inputs)
                    ), model.get_attention_mask(inputs), model.get_key_padding_mask(inputs))
                    # [batch_size, seq_len, hidden_size]
                    loss = 0
                    valid_steps = 0
                    for t in range(inputs.size(1) - 1):  # 遍历时间步
                        valid_mask = (inputs[:, t] != 0) & (answers[:, t] != 0)
                        if not valid_mask.any():
                            continue
                        hidden_t = output[:, t][valid_mask]  # [valid_count, hidden_size]
                        pos_items_t = answers[:, t][valid_mask].clamp(1, num_items)
                        if loss_type == 'bpr':
                            neg_items_t = torch.tensor(
                                [neg_sample(set(inputs[i][inputs[i] != 0].cpu().numpy()), num_items, popularities)
                                for i in range(inputs.size(0)) if valid_mask[i]],
                                dtype=torch.long, device=device
                            )
                            pos_scores = compute_bpr_scores(model, hidden_t, pos_items_t)
                            neg_scores = compute_bpr_scores(model, hidden_t, neg_items_t)
                            loss_t = bpr_loss(pos_scores, neg_scores)
                        else:  # ce
                            scores = compute_ce_scores(model, hidden_t)
                            target = pos_items_t - 1
                            loss_t = criterion(scores, target)
                        if not torch.isnan(loss_t):
                            loss += loss_t
                            valid_steps += 1
                    if valid_steps > 0:
                        loss = loss / valid_steps  # 平均损失
                    else:
                        loss = torch.tensor(0.0, device=device, requires_grad=True)
                else:  # GRU4Rec
                    hidden = model(inputs, lengths)  # [batch_size, hidden_size]
                    pos_items_single = answers[:, 0].clamp(1, num_items)
                    if loss_type == 'bpr':
                        neg_items_single = torch.tensor(
                            [neg_sample(set(inputs[i][inputs[i] != 0].cpu().numpy()), num_items, popularities) for i in range(inputs.size(0))],
                            dtype=torch.long, device=device
                        )
                        pos_scores = compute_bpr_scores(model, hidden, pos_items_single)
                        neg_scores = compute_bpr_scores(model, hidden, neg_items_single)
                        loss = bpr_loss(pos_scores, neg_scores)
                    else:  # ce
                        scores = compute_ce_scores(model, hidden)
                        target = pos_items_single
                        loss = criterion(scores, target)
            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
            else:
                logging.warning(f"Epoch {epoch+1}, Batch {batch_idx}, 损失为 nan，跳过优化步骤")
        logging.info(f'Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(train_loader):.4f}')

        valid_results = {}
        for k in topk_list:
            if model_type == 'LightGCN':
                valid_recall, valid_ndcg = lightgcn_evaluate(model, valid_loader, device, adj, num_users, k)
            elif model_type in ['GRU4Rec', 'SASRec']:
                valid_recall, valid_ndcg = seq_evaluate(model, valid_loader, device, k)
            elif model_type == 'BERT4Rec':
                valid_recall, valid_ndcg = bert4rec_evaluate(model, valid_loader, device, k, loss_type)
            valid_results[k] = (valid_recall, valid_ndcg)
            logging.info(f'Valid Recall@{k}: {valid_recall:.4f}, NDCG@{k}: {valid_ndcg:.4f}')

        valid_ndcg = valid_results[10][1]
        scheduler.step(valid_ndcg)

        if valid_ndcg > best_ndcg:
            best_ndcg = valid_ndcg
            torch.save(model.state_dict(), best_model_path)
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                logging.info(f'早停触发')
                break

    # 原始test评估代码,没有数据收集
    # model.load_state_dict(torch.load(best_model_path))
    # results = {}
    # for k in topk_list:
    #     if model_type == 'LightGCN':
    #         test_recall, test_ndcg = lightgcn_evaluate(model, test_loader, device, adj, num_users, k)
    #     elif model_type in ['GRU4Rec', 'SASRec']:
    #         test_recall, test_ndcg = seq_evaluate(model, test_loader, device, k)
    #     elif model_type == 'BERT4Rec':
    #         test_recall, test_ndcg = bert4rec_evaluate(model, test_loader, device, k, loss_type)
    #     results[k] = (test_recall, test_ndcg)
    #     logging.info(f'Test Recall@{k}: {test_recall:.4f}, NDCG@{k}: {test_ndcg:.4f}')

    # logging.info(f"\nFinal Results for {model_type} with {loss_type.upper()} loss:")
    # for k in topk_list:
    #     recall, ndcg = results[k]
    #     logging.info(f'Topk={k}: Test Recall@{k}: {recall:.4f}, NDCG@{k}: {ndcg:.4f}')

    # 修改后的测试评估部分
    model.load_state_dict(torch.load(best_model_path))
    results = {}
    
    # 保存测试结果
    output_file = f'/home/zengjunchao/code/Agent4Rec/recommenders/models/output/{model_type}/test_results_{model_type}_{loss_type}.json'
    save_test_results(
        model=model,
        model_type=model_type,
        test_loader=test_loader,
        device=device,
        adj=adj,
        num_users=num_users,
        num_items=num_items,
        loss_type=loss_type,
        k=10,
        output_file=output_file
    )
    
    # 分析测试结果
    analysis_summary = analyze_results(
        input_file=output_file,
        prob_threshold=0.1,  # 设置概率阈值
        normalize_probs=False  # 通常设为 False，因为 softmax 已归一化
    )
    
    # 记录原始评估指标
    for k in topk_list:
        if model_type == 'LightGCN':
            test_recall, test_ndcg = lightgcn_evaluate(model, test_loader, device, adj, num_users, k)
        elif model_type in ['GRU4Rec', 'SASRec']:
            test_recall, test_ndcg = seq_evaluate(model, test_loader, device, k)
        elif model_type == 'BERT4Rec':
            test_recall, test_ndcg = bert4rec_evaluate(model, test_loader, device, k, loss_type)
        results[k] = (test_recall, test_ndcg)
        logging.info(f'测试集 Recall@{k}: {test_recall:.4f}, NDCG@{k}: {test_ndcg:.4f}')

    logging.info(f"\n{model_type} 使用 {loss_type.upper()} 损失的最终结果:")
    for k in topk_list:
        recall, ndcg = results[k]
        logging.info(f'Topk={k}: 测试集 Recall@{k}: {recall:.4f}, NDCG@{k}: {ndcg:.4f}')
    logging.info(f"分析摘要:\n{json.dumps(analysis_summary, indent=4)}")

# ================== 入口 ==================
if __name__ == '__main__':
    if len(sys.argv) > 1:
        model_type = sys.argv[1]
        device_id = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        loss_type = sys.argv[3] if len(sys.argv) > 3 else ('ce' if model_type == 'BERT4Rec' else 'bpr')
        train_model(model_type, device_id, loss_type)
    else:
        print("Usage: python main.py <model_type> [device_id] [loss_type]")