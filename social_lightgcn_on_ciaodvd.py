#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Social-LightGCN 端到端脚本（CiaoDVD）
把社交关系直接拼入二分图 + 社交对比损失 + 困难负采样 + 多任务动态加权
"""
import os
import random
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# ========= 基础配置 =========
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DATA_PATH = r"./ciaodvd"
EMBEDDING_DIM = 128
NUM_LAYERS = 2
LEARNING_RATE = 3e-3
EPOCHS = 150
BATCH_SIZE = 1024
K = 10
SOCIAL_REG_WEIGHT = 0.5        # 社交对比损失整体缩放
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========= 工具函数 =========
def degree(index, num_nodes, dtype=None):
    """简易度计算"""
    if dtype is None:
        dtype = torch.float32
    out = torch.zeros(num_nodes, dtype=dtype, device=index.device)
    return out.scatter_add_(0, index, torch.ones_like(index, dtype=dtype))

# ========= 可视化函数 =========
def plot_training_curves(loss_history, save_path='training_curves.png'):
    """
    绘制并保存训练损失曲线
    
    Args:
        loss_history: 包含训练历史的字典
        save_path: 图片保存路径
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Curves', fontsize=16, fontweight='bold')
    
    # 提取数据
    epochs = list(range(1, len(loss_history['bpr_loss']) + 1))
    
    # 1. BPR损失曲线
    ax = axes[0, 0]
    ax.plot(epochs, loss_history['bpr_loss'], 'b-', linewidth=2, label='BPR Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('BPR Loss')
    ax.set_title('BPR Loss Curve')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 2. 社交对比损失曲线
    ax = axes[0, 1]
    ax.plot(epochs, loss_history['social_loss'], 'r-', linewidth=2, label='Social Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Social Contrast Loss')
    ax.set_title('Social Contrast Loss Curve')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 3. 总损失曲线
    ax = axes[0, 2]
    total_loss = [b + s for b, s in zip(loss_history['bpr_loss'], loss_history['social_loss'])]
    ax.plot(epochs, total_loss, 'g-', linewidth=2, label='Total Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss Curve (BPR + Social)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 4. 多任务权重曲线
    ax = axes[1, 0]
    if 'sigma_bpr' in loss_history and 'sigma_soc' in loss_history:
        ax.plot(epochs, loss_history['sigma_bpr'], 'b-', linewidth=2, label='σ_bpr (BPR weight)')
        ax.plot(epochs, loss_history['sigma_soc'], 'r-', linewidth=2, label='σ_soc (Social weight)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Task Weight')
        ax.set_title('Multi-Task Weights (σ values)')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 5. 验证Recall曲线
    ax = axes[1, 1]
    if 'val_recall' in loss_history:
        val_epochs = [e for e in epochs if (e-1) % 5 == 0]
        val_recalls = loss_history['val_recall']
        ax.plot(val_epochs, val_recalls, 'purple', linewidth=2, marker='o', markersize=6, label='Val Recall@10')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Recall@10')
        ax.set_title('Validation Recall Curve')
        ax.grid(True, alpha=0.3)
        ax.legend()
        # 标注最佳值
        if val_recalls:
            best_recall = max(val_recalls)
            best_epoch = val_epochs[val_recalls.index(best_recall)]
            ax.annotate(f'Best: {best_recall:.4f}\nEpoch: {best_epoch}', 
                       xy=(best_epoch, best_recall), 
                       xytext=(best_epoch+10, best_recall-0.05),
                       arrowprops=dict(arrowstyle='->', color='black'),
                       fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
    
    # 6. 验证NDCG曲线
    ax = axes[1, 2]
    if 'val_ndcg' in loss_history:
        val_epochs = [e for e in epochs if (e-1) % 5 == 0]
        val_ndcgs = loss_history['val_ndcg']
        ax.plot(val_epochs, val_ndcgs, 'orange', linewidth=2, marker='s', markersize=6, label='Val NDCG@10')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('NDCG@10')
        ax.set_title('Validation NDCG Curve')
        ax.grid(True, alpha=0.3)
        ax.legend()
        # 标注最佳值
        if val_ndcgs:
            best_ndcg = max(val_ndcgs)
            best_epoch = val_epochs[val_ndcgs.index(best_ndcg)]
            ax.annotate(f'Best: {best_ndcg:.4f}\nEpoch: {best_epoch}', 
                       xy=(best_epoch, best_ndcg), 
                       xytext=(best_epoch+10, best_ndcg-0.05),
                       arrowprops=dict(arrowstyle='->', color='black'),
                       fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[INFO] 训练曲线已保存至: {save_path}')

# ========= 1. 数据加载（同原脚本，略做封装） =========
def load_data(data_path, use_social=True):
    rating_file = os.path.join(data_path, 'ratings.txt')
    trust_file = os.path.join(data_path, 'trust.txt')


    # 读取评分
    ratings = []
    with open(rating_file, encoding='utf-8') as f:
        for line in f:
            p = line.strip().split(',')
            if len(p) < 5:
                continue
            try:
                u, i, r = int(p[0]), int(p[1]), float(p[4])
                if r >= 3:                      # 只保留正样本
                    ratings.append([u, i, r])
            except:
                continue
    ratings = pd.DataFrame(ratings, columns=['user_id', 'item_id', 'rating'])
    # 过滤低频
    user_cnt = ratings['user_id'].value_counts()
    item_cnt = ratings['item_id'].value_counts()
    ratings = ratings[ratings['user_id'].isin(user_cnt[user_cnt >= 3].index)]
    ratings = ratings[ratings['item_id'].isin(item_cnt[item_cnt >= 3].index)]
    # 重编号
    u_map = {u: i for i, u in enumerate(sorted(ratings['user_id'].unique()))}
    i_map = {i: j for j, i in enumerate(sorted(ratings['item_id'].unique()))}
    ratings['user_id'] = ratings['user_id'].map(u_map)
    ratings['item_id'] = ratings['item_id'].map(i_map)
    num_users, num_items = len(u_map), len(i_map)

    # 时间戳=顺序
    ratings = ratings.sort_values('user_id').reset_index(drop=True)
    ratings['timestamp'] = range(len(ratings))
    # 分割
    train_val, test = train_test_split(ratings, test_size=0.1, shuffle=False, random_state=SEED)
    train, val = train_test_split(train_val, test_size=1/9, shuffle=False, random_state=SEED)

    # 社交边
    social_edges = None
    if use_social and os.path.exists(trust_file):
        soc = []
        with open(trust_file, encoding='utf-8') as f:
            for line in f:
                p = line.strip().split(',')
                if len(p) < 3:
                    continue
                try:
                    s, t, v = int(p[0]), int(p[1]), float(p[2])
                    if v > 0 and s in u_map and t in u_map:
                        soc.append([u_map[s], u_map[t]])
                except:
                    continue
        if soc:
            social_edges = pd.DataFrame(soc, columns=['source_id', 'target_id'])

    def build_edge_index(df):
        usr = df['user_id'].values
        itm = df['item_id'].values + num_users
        edge = np.array([np.concatenate([usr, itm]),
                         np.concatenate([itm, usr])], dtype=np.int64)
        return torch.tensor(edge, dtype=torch.long)

    train_data = Data(edge_index=build_edge_index(train), num_nodes=num_users+num_items)
    val_data = Data(edge_index=build_edge_index(val), num_nodes=num_users+num_items)
    test_data = Data(edge_index=build_edge_index(test), num_nodes=num_users+num_items)
    for d in [train_data, val_data, test_data]:
        d.num_users, d.num_items = num_users, num_items
    train_data.df, val_data.df, test_data.df = train, val, test
    train_data.social_edges = social_edges
    return train_data, val_data, test_data, u_map, i_map


# ========= 2. 模型：大图包含社交边 =========
class SocialLightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, num_layers, social_edge_index=None):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        if social_edge_index is not None:
            self.register_buffer('social_edge_index', social_edge_index)
        else:
            self.social_edge_index = None

    def forward(self, ui_edge_index):
        if self.social_edge_index is not None:
            full_edge = torch.cat([ui_edge_index, self.social_edge_index], dim=1)
        else:
            full_edge = ui_edge_index
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_embeddings = [x]
        for _ in range(self.num_layers):
            x = self.propagate(full_edge, x)
            all_embeddings.append(x)
        # 简单平均
        layer_weights = torch.tensor([1.0/(i+1) for i in range(self.num_layers+1)],
                                     device=x.device, dtype=torch.float32)
        layer_weights = layer_weights / layer_weights.sum()
        x = sum(w * emb for w, emb in zip(layer_weights, all_embeddings))
        return x[:self.num_users], x[self.num_users:]

    def propagate(self, edge_index, x):
        row, col = edge_index
        deg = degree(row, num_nodes=x.size(0), dtype=x.dtype) + 1e-10
        norm = deg[row].pow(-0.5) * deg[col].pow(-0.5)
        out = scatter(x[col] * norm.view(-1, 1), row, dim=0, dim_size=x.size(0), reduce='add')
        return out

# ========= 3. 损失：BPR + 社交对比（多任务加权） =========
class BPRLoss(nn.Module):
    def __init__(self, reg_weight=1e-5):
        super().__init__()
        self.reg_weight = reg_weight

    def forward(self, pos_score, neg_score, user_emb, pos_emb, neg_emb):
        loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
        reg = self.reg_weight * (user_emb.norm(2).pow(2) + pos_emb.norm(2).pow(2) + neg_emb.norm(2).pow(2))
        return loss + reg

class SocialContrastLoss(nn.Module):
    def __init__(self, temperature=0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, user_emb, social_relations, batch_users):
        if social_relations is None or len(social_relations) == 0:
            return 0.0
        device = user_emb.device
        batch_users = batch_users.cpu().numpy()
        user_set = set(batch_users)
        pos_pairs = [(int(r['source_id']), int(r['target_id']))
                     for _, r in social_relations.iterrows()
                     if int(r['source_id']) in user_set and int(r['target_id']) in user_set]
        if not pos_pairs:
            return 0.0
        # 负样本
        all_possible = [(u, v) for u in batch_users for v in batch_users if u != v]
        existing = set(pos_pairs)
        neg_candidates = [p for p in all_possible if p not in existing]
        neg_pairs = random.sample(neg_candidates, k=len(pos_pairs)) if len(neg_candidates) > len(pos_pairs) else neg_candidates

        # 关键修复：把 list of ints 先转 Tensor，再索引
        def cos_sim(pairs):
            idx_a = torch.tensor([p[0] for p in pairs], device=device, dtype=torch.long)
            idx_b = torch.tensor([p[1] for p in pairs], device=device, dtype=torch.long)
            return F.cosine_similarity(user_emb[idx_a], user_emb[idx_b], dim=-1)

        pos_sim = cos_sim(pos_pairs)
        neg_sim = cos_sim(neg_pairs)
        pos_score = torch.exp(pos_sim / self.temperature)
        neg_score = torch.exp(neg_sim / self.temperature).sum()
        return -torch.log(pos_score / (pos_score + neg_score)).mean()

class MultiTaskLossWrapper(nn.Module):
    def __init__(self, social_reg_weight=1.0, device=None):
        super().__init__()
        if device is None:
            device = torch.device('cpu')
        self.log_var_bpr = nn.Parameter(torch.zeros(1, device=device))
        self.log_var_soc = nn.Parameter(torch.zeros(1, device=device))
        self.social_reg_weight = social_reg_weight

    def forward(self, bpr_loss, social_loss):
        precision_bpr = torch.exp(-self.log_var_bpr)
        precision_soc = torch.exp(-self.log_var_soc)
        return precision_bpr * bpr_loss + self.log_var_bpr + \
               precision_soc * social_loss * self.social_reg_weight + self.log_var_soc
# ========= 4. Dataset & Loader =========
class SocialDataset(Dataset):
    def __init__(self, df, social_relations, num_users, num_items):
        self.users = df['user_id'].values
        self.items = df['item_id'].values
        self.num_users = num_users
        self.num_items = num_items
        self.social_relations = social_relations
        self.user_items = {}
        for u, i in zip(self.users, self.items):
            self.user_items.setdefault(u, set()).add(i)
        # 流行度权重
        item_cnt = np.bincount(self.items, minlength=num_items)
        self.pop_weights = (item_cnt + 1) / (item_cnt + 1).sum()

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u = self.users[idx]
        i = self.items[idx]
        # 负采样（流行度+拒绝）
        while True:
            j = np.random.choice(self.num_items, p=self.pop_weights)
            if j not in self.user_items[u]:
                break
        return u, i, j

    def get_social_batch(self, batch_size=256):
        if self.social_relations is None or len(self.social_relations) == 0:
            return None, None
        sampled = self.social_relations.sample(n=min(batch_size, len(self.social_relations)), replace=False)
        users = set(sampled['source_id']).union(set(sampled['target_id']))
        users = torch.tensor(list(users), dtype=torch.long)
        return sampled, users

# ========= 5. 训练 =========
def train_model(model, train_data, val_data, epochs, k=10):
    train_dataset = SocialDataset(train_data.df, train_data.social_edges,
                                  train_data.num_users, train_data.num_items)
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    bpr_loss_fn = BPRLoss(reg_weight=1e-5)
    soc_loss_fn = SocialContrastLoss(temperature=0.2)
    mt_loss_fn = MultiTaskLossWrapper(social_reg_weight=SOCIAL_REG_WEIGHT, device=DEVICE)
    optimizer = optim.Adam(list(model.parameters()) + list(mt_loss_fn.parameters()),
                           lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True)

    best_recall = 0.0
    patience = 15
    no_improve = 0
    
    # 添加：训练历史记录
    loss_history = {
        'bpr_loss': [],
        'social_loss': [],
        'sigma_bpr': [],
        'sigma_soc': [],
        'val_recall': [],
        'val_ndcg': []
    }
    
    for epoch in range(epochs):
        model.train()
        total_bpr, total_soc = 0., 0.
        for batch in tqdm(loader, desc=f'Epoch {epoch+1}/{epochs}'):
            users, pos, neg = [x.to(DEVICE) for x in batch]
            user_emb, item_emb = model(train_data.edge_index.to(DEVICE))

            pos_score = (user_emb[users] * item_emb[pos]).sum(1)
            neg_score = (user_emb[users] * item_emb[neg]).sum(1)
            bpr_loss = bpr_loss_fn(pos_score, neg_score,
                                   user_emb[users], item_emb[pos], item_emb[neg])

            social_batch, social_users = train_dataset.get_social_batch()
            soc_loss = soc_loss_fn(user_emb, social_batch, social_users) \
                       if social_users is not None and len(social_users) > 0 else torch.tensor(0., device=DEVICE)

            loss = mt_loss_fn(bpr_loss, soc_loss)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_bpr += bpr_loss.item()
            total_soc += soc_loss.item() if isinstance(soc_loss, torch.Tensor) else soc_loss
        
        # 记录每个epoch的平均损失
        avg_bpr = total_bpr / len(loader)
        avg_soc = total_soc / len(loader)
        loss_history['bpr_loss'].append(avg_bpr)
        loss_history['social_loss'].append(avg_soc)
        loss_history['sigma_bpr'].append(mt_loss_fn.log_var_bpr.exp().item())
        loss_history['sigma_soc'].append(mt_loss_fn.log_var_soc.exp().item())
        
        print(f'Epoch {epoch+1}  BPR={avg_bpr:.4f}  '
              f'Soc={avg_soc:.4f}  '
              f'σ_bpr={mt_loss_fn.log_var_bpr.exp().item():.3f}  '
              f'σ_soc={mt_loss_fn.log_var_soc.exp().item():.3f}')
        
        # 验证
        if (epoch+1) % 5 == 0:
            val_recall, val_ndcg = evaluate(model, val_data, train_data, k=k, mode='val')
            loss_history['val_recall'].append(val_recall)
            loss_history['val_ndcg'].append(val_ndcg)
            print(f'Val Recall@{k}={val_recall:.4f}  NDCG@{k}={val_ndcg:.4f}')
            if val_recall > best_recall:
                best_recall = val_recall
                no_improve = 0
                best_state = model.state_dict().copy()
            else:
                no_improve += 1
            scheduler.step(val_recall)
            if no_improve >= patience:
                print('Early stop!')
                break
    
    model.load_state_dict(best_state)
    
    # 添加：返回损失历史
    return model, loss_history

# ========= 6. 评估 =========
def evaluate(model, data, train_data=None, val_data=None, k=10, mode='val'):
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model(data.edge_index.to(DEVICE))
        df = data.df
        users = df['user_id'].unique()

        # 1. 构造过滤集合（测试集本身不过滤）
        if mode == 'val':
            filter_set = set(zip(train_data.df['user_id'], train_data.df['item_id']))
        elif mode == 'test':
            filter_set = set(zip(train_data.df['user_id'], train_data.df['item_id']))
            filter_set.update(set(zip(val_data.df['user_id'], val_data.df['item_id'])))
        else:
            filter_set = set()

        # 2. 测试交互
        test_dict = {}
        for u, i in zip(df['user_id'], df['item_id']):
            test_dict.setdefault(u, set()).add(i)

        recalls, ndcgs = [], []
        for u in tqdm(users, desc=f'Eval {mode}'):
            emb = user_emb[u].unsqueeze(0)
            scores = torch.matmul(emb, item_emb.t()).squeeze()
            # 屏蔽历史
            for (uu, ii) in filter_set:
                if uu == u:
                    scores[ii] = -1e10
            topk = torch.topk(scores, k)[1].cpu().numpy()
            rel = test_dict.get(u, set())
            if not rel:
                continue
            hits = len(set(topk) & rel)
            recall = hits / len(rel)
            dcg = sum(1 / np.log2(i+2) for i, item in enumerate(topk) if item in rel)
            idcg = sum(1 / np.log2(i+2) for i in range(min(k, len(rel))))
            ndcg = dcg / idcg if idcg > 0 else 0.
            recalls.append(recall)
            ndcgs.append(ndcg)
        return np.mean(recalls), np.mean(ndcgs)

# ========= 7. 主入口 =========
def main():
    print('='*60)
    print('Social-LightGCN on CiaoDVD （社交边入图 + 对比损失 + 多任务）')
    print('='*60)
    train_data, val_data, test_data, u_map, i_map = load_data(DATA_PATH, use_social=True)
    print(f'[Data] 用户={train_data.num_users} 物品={train_data.num_items} '
          f'训练={len(train_data.df)} 验证={len(val_data.df)} 测试={len(test_data.df)}')
    if train_data.social_edges is not None:
        print(f'[Data] 社交边={len(train_data.social_edges)}')

    # 社交边 tensor
    if train_data.social_edges is not None and len(train_data.social_edges) > 0:
        soc_edge = torch.tensor(train_data.social_edges[['source_id', 'target_id']].values.T,
                                dtype=torch.long)
        soc_edge = torch.cat([soc_edge, soc_edge.flip(0)], dim=1)  # 双向
    else:
        soc_edge = None

    model = SocialLightGCN(train_data.num_users, train_data.num_items,
                           EMBEDDING_DIM, NUM_LAYERS, soc_edge).to(DEVICE)
    print(f'[Model] 参数: 嵌入维={EMBEDDING_DIM} 层数={NUM_LAYERS} 学习率={LEARNING_RATE}')

    # 修改：接收损失历史
    best_model, loss_history = train_model(model, train_data, val_data, epochs=EPOCHS, k=K)
    
    # 添加：绘制训练曲线
    plot_training_curves(loss_history, save_path='social_lightgcn_training_curves.png')

    # 测试
    test_recall, test_ndcg = evaluate(best_model, test_data, train_data=train_data,val_data=val_data, k=K, mode='test')
    print(f'\n[Test] Recall@{K}={test_recall:.4f}  NDCG@{K}={test_ndcg:.4f}')

    # 保存
    torch.save({'model_state': best_model.state_dict(),
                'u_map': u_map, 'i_map': i_map,
                'test_recall': test_recall, 'test_ndcg': test_ndcg,
                'loss_history': loss_history},  # 添加：保存损失历史
               'social_lightgcn_ciaodvd_model.pth')
    
    # 保存损失历史到文本文件
    with open('social_lightgcn_loss_history.txt', 'w') as f:
        f.write('Epoch\tBPR Loss\tSocial Loss\tσ_bpr\tσ_soc\n')
        for i, (bpr, soc, sig_bpr, sig_soc) in enumerate(zip(
            loss_history['bpr_loss'], 
            loss_history['social_loss'], 
            loss_history['sigma_bpr'],
            loss_history['sigma_soc']
        ), 1):
            f.write(f'{i}\t{bpr:.6f}\t{soc:.6f}\t{sig_bpr:.6f}\t{sig_soc:.6f}\n')
        if loss_history['val_recall']:
            f.write('\nValidation Results (every 5 epochs):\n')
            f.write('Epoch\tRecall@10\tNDCG@10\n')
            for i, (recall, ndcg) in enumerate(zip(
                loss_history['val_recall'], 
                loss_history['val_ndcg']
            ), 1):
                f.write(f'{i*5}\t{recall:.6f}\t{ndcg:.6f}\n')
    
    with open('social_lightgcn_results.txt', 'w') as f:
        f.write(f'Test Recall@{K}={test_recall:.4f}\n')
        f.write(f'Test NDCG@{K}={test_ndcg:.4f}\n')
    print('[INFO] 模型、损失历史与结果已保存。')

if __name__ == '__main__':
    main()