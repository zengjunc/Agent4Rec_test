import torch
import numpy as np
import json
import logging
import os
from collections import defaultdict

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def compute_ce_scores(model, hidden):
    """计算 CE 损失的 logits（物品索引从 1 到 num_items）。"""
    from train_all import GRU4Rec
    if isinstance(model, GRU4Rec):
        scores = hidden[:, 1:]  # GRU4Rec 直接输出所有物品的 logits
    else:
        item_emb = model.item_embedding.weight[1:]  # 其他模型使用 item_embedding
        bias = model.output_bias[1:] if hasattr(model, 'output_bias') else torch.zeros(item_emb.size(0), device=hidden.device)
        scores = hidden @ item_emb.t() + bias
    return scores

def compute_bpr_scores(model, hidden, items):
    """计算 BPR 损失的得分。"""
    from train_all import GRU4Rec
    if isinstance(model, GRU4Rec):
        scores = hidden.gather(1, items.unsqueeze(1)).squeeze(1)  # 直接从 GRU 输出中获取对应物品的得分
    else:
        emb = model.item_embedding(items)  # 其他模型使用 item_embedding
        scores = (hidden * emb).sum(-1)
        if hasattr(model, 'output_bias'):
            scores += model.output_bias[items]
    return scores

def save_test_results(model, model_type, test_loader, device, adj=None, num_users=None, num_items=None, loss_type='bpr', k=10, output_file='test_results.json'):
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
    
    model.eval()
    results = defaultdict(dict)
    with torch.no_grad():
        if model_type == 'LightGCN':
            embeddings = model(adj)
            user_emb = embeddings[:num_users]
            item_emb = embeddings[num_users:]
            for user, pos_item, _ in test_loader:
                user, pos_item = user.to(device), pos_item.to(device)
                user_hidden = user_emb[user]
                scores = user_hidden @ item_emb.t()
                scores = torch.softmax(scores, dim=1)
                top_scores, top_indices = torch.topk(scores, k, dim=1)
                top_indices = top_indices.cpu().numpy().astype(int) + num_users
                top_scores = top_scores.cpu().numpy().astype(float)
                for i in range(user.size(0)):
                    u_id = int(user[i].item())
                    true_item = int(pos_item[i].item())
                    pred_items = top_indices[i].tolist()
                    if true_item in pred_items:  # 仅保存真实物品在 top-K 中的结果
                        preds = [(int(item_id), float(score)) for item_id, score in zip(top_indices[i], top_scores[i])]
                        results[u_id]['preds'] = preds
                        results[u_id]['true'] = true_item
        elif model_type in ['GRU4Rec', 'SASRec']:
            for user_ids, inputs, answers, lengths in test_loader:
                inputs, answers, lengths = inputs.to(device), answers.to(device), lengths.to(device)
                hidden = model(inputs, lengths)
                if loss_type == 'ce':
                    scores = compute_ce_scores(model, hidden)
                    scores = torch.softmax(scores, dim=1)
                else:  # bpr
                    if model_type == 'GRU4Rec':
                        # GRU4Rec 的 hidden 已经是 [batch_size, num_items + 1] 的得分
                        scores = hidden[:, 1:]  # 忽略 padding 索引 0
                        scores = torch.softmax(scores, dim=1)
                    else:  # SASRec
                        # 计算所有物品的得分
                        item_indices = torch.arange(1, num_items + 1, device=device)
                        item_emb = model.item_embedding(item_indices)
                        scores = (hidden.unsqueeze(1) * item_emb.unsqueeze(0)).sum(-1)  # [batch_size, num_items]
                        if hasattr(model, 'output_bias'):
                            bias = model.output_bias[1:num_items + 1]
                            scores = scores + bias.unsqueeze(0)
                        scores = torch.softmax(scores, dim=1)
                top_scores, top_indices = torch.topk(scores, k, dim=1)
                top_indices = top_indices.cpu().numpy().astype(int) + 1
                top_scores = top_scores.cpu().numpy().astype(float)
                for i in range(user_ids.size(0)):
                    u_id = int(user_ids[i].item())
                    true_item = int(answers[i, 0].item())
                    pred_items = top_indices[i].tolist()
                    if true_item in pred_items:  # 仅保存真实物品在 top-K 中的结果
                        preds = [(int(item_id), float(score)) for item_id, score in zip(top_indices[i], top_scores[i])]
                        results[u_id]['preds'] = preds
                        results[u_id]['true'] = true_item
        elif model_type == 'BERT4Rec':
            for batch in test_loader:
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
                test_item_emb = model.item_embedding.weight[1:num_items+1]
                bias = model.output_bias[1:num_items+1]
                logits = torch.matmul(seq_output_masked, test_item_emb.t()) + bias
                scores = torch.softmax(logits, dim=-1)
                for b in range(B):
                    valid_mask = (pos_items[b] > 0)
                    score = scores[b, valid_mask]
                    top_scores, top_indices = torch.topk(score, k=k, dim=-1)
                    top_indices = top_indices.cpu().numpy().astype(int).flatten() + 1
                    top_scores = top_scores.cpu().numpy().astype(float).flatten()
                    true_item = int(answers[b].item())
                    pred_items = top_indices.tolist()
                    if true_item in pred_items:  # 仅保存真实物品在 top-K 中的结果
                        preds = [(int(item_id), float(score)) for item_id, score in zip(top_indices, top_scores)]
                        results[b]['preds'] = preds
                        results[b]['true'] = true_item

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