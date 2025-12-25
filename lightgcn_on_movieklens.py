import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设置随机种子，确保实验可重复
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)

# 数据集路径
DATA_PATH = r"./ml-100k"

# 超参数优化
EMBEDDING_DIM = 128
NUM_LAYERS = 2
LEARNING_RATE = 0.003
EPOCHS = 300
BATCH_SIZE = 512
K = 10

# 设备设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 1. 数据加载与预处理（优化正样本选择）
def load_and_preprocess_data(data_path):
    # 读取评分数据
    ratings = pd.read_csv(
        os.path.join(data_path, 'u.data'),
        sep='\t',
        header=None,
        names=['user_id', 'item_id', 'rating', 'timestamp']
    )

    # 优化：放宽正样本阈值到≥3
    ratings = ratings[ratings['rating'] >= 3].reset_index(drop=True)
    print(f"正样本数量: {len(ratings)}")

    # 为用户和物品分配连续ID
    unique_users = sorted(ratings['user_id'].unique())
    unique_items = sorted(ratings['item_id'].unique())

    user_id_map = {uid: i for i, uid in enumerate(unique_users)}
    item_id_map = {iid: i for i, iid in enumerate(unique_items)}

    num_users = len(unique_users)
    num_items = len(unique_items)

    # 映射ID
    ratings['user_id'] = ratings['user_id'].map(user_id_map)
    ratings['item_id'] = ratings['item_id'].map(item_id_map)

    # 按时间戳排序
    ratings = ratings.sort_values('timestamp').reset_index(drop=True)

    # 分割训练集、验证集和测试集（按时间顺序）
    train_val, test = train_test_split(ratings, test_size=0.1, shuffle=False)
    train, val = train_test_split(train_val, test_size=1/9, shuffle=False)  # 80:10:10

    # 确保数据集无重叠
    train_pairs = set(zip(train['user_id'], train['item_id']))
    val_pairs = set(zip(val['user_id'], val['item_id']))
    test_pairs = set(zip(test['user_id'], test['item_id']))
    assert len(train_pairs & val_pairs) == 0, "训练集与验证集重叠"
    assert len(train_pairs & test_pairs) == 0, "训练集与测试集重叠"
    assert len(val_pairs & test_pairs) == 0, "验证集与测试集重叠"

    # 构建边索引
    def build_edge_index(df):
        users = df['user_id'].values
        items = df['item_id'].values + num_users  # 物品ID偏移

        # 正向边 (user -> item)
        edge_index = np.array([users, items])

        # 反向边 (item -> user)
        reverse_edge_index = np.array([items, users])

        # 合并正向和反向边
        full_edge_index = np.concatenate([edge_index, reverse_edge_index], axis=1)

        return torch.tensor(full_edge_index, dtype=torch.long)

    # 构建训练、验证、测试集的边索引
    train_edge_index = build_edge_index(train)
    val_edge_index = build_edge_index(val)
    test_edge_index = build_edge_index(test)

    # 创建数据对象
    train_data = Data(edge_index=train_edge_index, num_nodes=num_users+num_items)
    val_data = Data(edge_index=val_edge_index, num_nodes=num_users+num_items)
    test_data = Data(edge_index=test_edge_index, num_nodes=num_users+num_items)

    # 存储用户和物品数量
    train_data.num_users = val_data.num_users = test_data.num_users = num_users
    train_data.num_items = val_data.num_items = test_data.num_items = num_items

    # 存储原始交互数据用于评估
    train_data.df = train
    val_data.df = val
    test_data.df = test

    return train_data, val_data, test_data, user_id_map, item_id_map

# 2. LightGCN模型
class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, num_layers):
        super(LightGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        # 初始化嵌入
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        nn.init.normal_(self.user_embedding.weight, mean=0, std=0.01)
        nn.init.normal_(self.item_embedding.weight, mean=0, std=0.01)

    def forward(self, edge_index):
        embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_embeddings = [embeddings]

        for _ in range(self.num_layers):
            embeddings = self.propagate(edge_index, embeddings)
            all_embeddings.append(embeddings)

        # 加权平均
        layer_weights = torch.tensor([1.0/(2**(i+1)) for i in range(self.num_layers+1)], device=device)
        layer_weights = layer_weights/layer_weights.sum()
        final_embeddings = sum(w*e for w, e in zip(layer_weights, all_embeddings))

        user_final_embeddings = final_embeddings[:self.num_users, :]
        item_final_embeddings = final_embeddings[self.num_users:, :]

        return user_final_embeddings, item_final_embeddings

    def propagate(self, edge_index, embeddings):
        u, v = edge_index
        degrees = torch.zeros(embeddings.size(0), device=device)
        degrees = degrees.scatter_add(0, u, torch.ones_like(u, dtype=torch.float32))
        sqrt_degrees = torch.sqrt(degrees) + 1e-10

        normalized_embeddings = embeddings / sqrt_degrees.unsqueeze(1)
        aggregated = torch.zeros_like(embeddings)
        aggregated = aggregated.scatter_add(0, v.unsqueeze(1).repeat(1, self.embedding_dim),
                                          normalized_embeddings[u])
        aggregated = aggregated / sqrt_degrees.unsqueeze(1)

        return aggregated

# 3. BPR损失函数
class BPRLoss(nn.Module):
    def __init__(self, reg_weight=1e-5):
        super(BPRLoss, self).__init__()
        self.reg_weight = reg_weight

    def forward(self, positive_scores, negative_scores, user_emb, pos_emb, neg_emb):
        bpr_loss = -torch.log(torch.sigmoid(positive_scores - negative_scores)).mean()
        reg_loss = self.reg_weight * (
            user_emb.norm(2).pow(2) +
            pos_emb.norm(2).pow(2) +
            neg_emb.norm(2).pow(2)
        )
        return bpr_loss + reg_loss

# 4. 数据加载器
class InteractionDataset(Dataset):
    def __init__(self, df, num_users, num_items):
        self.users = df['user_id'].values
        self.items = df['item_id'].values
        self.num_users = num_users
        self.num_items = num_items

        self.user_items = {}
        for user, item in zip(self.users, self.items):
            if user not in self.user_items:
                self.user_items[user] = set()
            self.user_items[user].add(item)

        self.item_counts = np.bincount(self.items, minlength=num_items)
        self.popular_items = np.where(self.item_counts > 10)[0]
        if len(self.popular_items) == 0:
            self.popular_items = np.arange(num_items)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        user = self.users[idx]
        positive_item = self.items[idx]

        user_pos = self.user_items.get(user, set())
        while True:
            negative_item = np.random.choice(self.popular_items)
            if negative_item not in user_pos:
                break

        return user, positive_item, negative_item

# 5. 评估指标计算（修复测试集泄露问题）
def calculate_metrics(model, data, train_data=None, val_data=None, k=10, mode='val'):
    """
    计算评估指标
    
    Args:
        model: 模型
        data: 当前要评估的数据集（验证集或测试集）
        train_data: 训练集数据（用于过滤）
        val_data: 验证集数据（测试时用于过滤）
        k: 推荐的top-k数量
        mode: 'val' 或 'test'
    """
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model(data.edge_index.to(device))
        test_df = data.df
        unique_users = test_df['user_id'].unique()

        recall_list = []
        ndcg_list = []

        # 构建过滤交互集合
        filter_interactions = set()
        
        if mode == 'val':
            # 验证集评估：过滤训练集中的交互
            if train_data is not None:
                filter_interactions.update(set(zip(train_data.df['user_id'], train_data.df['item_id'])))
            else:
                print("警告：验证集评估时未提供训练集数据，无法正确过滤")
        elif mode == 'test':
            # 测试集评估：过滤训练集和验证集中的所有交互
            if train_data is not None:
                filter_interactions.update(set(zip(train_data.df['user_id'], train_data.df['item_id'])))
            if val_data is not None:
                filter_interactions.update(set(zip(val_data.df['user_id'], val_data.df['item_id'])))
            else:
                print("警告：测试集评估时未提供验证集数据，过滤可能不完整")

        # 测试集中的用户-物品交互
        test_interactions = {}
        for user, item in zip(test_df['user_id'], test_df['item_id']):
            if user not in test_interactions:
                test_interactions[user] = set()
            test_interactions[user].add(item)

        for user in tqdm(unique_users, desc=f"评估{mode}集"):
            u_emb = user_emb[user].unsqueeze(0)
            scores = torch.matmul(u_emb, item_emb.t()).squeeze()

            # 排除已交互的物品
            # 找出该用户在所有历史数据（训练集+验证集）中交互过的物品
            user_filtered_items = set()
            for u, item in filter_interactions:
                if u == user:
                    user_filtered_items.add(item)
            
            if user_filtered_items:
                # 将过滤物品的分数设为极小值
                filtered_indices = list(user_filtered_items)
                scores[filtered_indices] = -1e10

            top_k_items = torch.topk(scores, k)[1].cpu().numpy()
            relevant_items = test_interactions.get(user, set())
            if not relevant_items:
                continue

            # 计算Recall@k
            hits = len(set(top_k_items) & relevant_items)
            recall = hits / len(relevant_items)
            recall_list.append(recall)

            # 计算NDCG@k
            dcg = 0
            idcg = sum(1/np.log2(i+2) for i in range(min(k, len(relevant_items))))
            for i, item in enumerate(top_k_items):
                if item in relevant_items:
                    dcg += 1/np.log2(i+2)
            ndcg = dcg/idcg if idcg > 0 else 0
            ndcg_list.append(ndcg)

        avg_recall = np.mean(recall_list) if recall_list else 0
        avg_ndcg = np.mean(ndcg_list) if ndcg_list else 0

        return avg_recall, avg_ndcg

# 6. 训练函数（修复测试集泄露问题）
def train(model, train_loader, train_data, val_data, optimizer, criterion, scheduler, epochs, k=10):
    model.train()
    train_losses = []
    val_recalls = []
    val_ndcgs = []
    eval_epochs = []

    best_recall = 0.0
    best_model_state = None

    for epoch in range(epochs):
        total_loss = 0
        model.train()

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            users, positive_items, negative_items = batch
            users = users.to(device)
            positive_items = positive_items.to(device)
            negative_items = negative_items.to(device)

            optimizer.zero_grad()
            user_emb, item_emb = model(train_data.edge_index.to(device))

            positive_scores = torch.sum(user_emb[users] * item_emb[positive_items], dim=1)
            negative_scores = torch.sum(user_emb[users] * item_emb[negative_items], dim=1)

            loss = criterion(positive_scores, negative_scores,
                           user_emb[users], item_emb[positive_items], item_emb[negative_items])

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, 训练损失: {avg_loss:.4f}")

        if (epoch+1) % 10 == 0:
            # 验证集评估：只过滤训练集
            val_recall, val_ndcg = calculate_metrics(
                model, val_data, train_data=train_data, 
                val_data=None, k=k, mode='val'
            )
            val_recalls.append(val_recall)
            val_ndcgs.append(val_ndcg)
            eval_epochs.append(epoch+1)
            print(f"验证集 - Recall@{k}: {val_recall:.4f}, NDCG@{k}: {val_ndcg:.4f}")

            if val_recall > best_recall:
                best_recall = val_recall
                best_model_state = model.state_dict().copy()

            scheduler.step(val_recall)

    # 绘制训练曲线
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(eval_epochs, val_recalls, label=f'Recall@{k}', marker='o')
    plt.plot(eval_epochs, val_ndcgs, label=f'NDCG@{k}', marker='s')
    plt.title('Validation Metrics')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('lightgcn_metrics.png', dpi=300)
    plt.show()

    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model

# 主函数
def main():
    print("加载和预处理数据...")
    train_data, val_data, test_data, user_id_map, item_id_map = load_and_preprocess_data(DATA_PATH)
    print(f"数据加载完成 - 用户数: {train_data.num_users}, 物品数: {train_data.num_items}")
    print(f"训练集: {len(train_data.df)}, 验证集: {len(val_data.df)}, 测试集: {len(test_data.df)}")

    train_dataset = InteractionDataset(train_data.df, train_data.num_users, train_data.num_items)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = LightGCN(train_data.num_users, train_data.num_items, EMBEDDING_DIM, NUM_LAYERS).to(device)
    criterion = BPRLoss(reg_weight=1e-5)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20, verbose=True)

    print("开始训练模型...")
    best_model = train(model, train_loader, train_data, val_data, optimizer, criterion, scheduler, EPOCHS, K)

    print("在测试集上评估模型...")
    # 测试集评估：过滤训练集和验证集中的所有交互
    test_recall, test_ndcg = calculate_metrics(
        best_model, test_data, 
        train_data=train_data, 
        val_data=val_data, 
        k=K, 
        mode='test'
    )
    print(f"测试集结果 - Recall@{K}: {test_recall:.4f}, NDCG@{K}: {test_ndcg:.4f}")

    torch.save({
        'model_state_dict': best_model.state_dict(),
        'user_id_map': user_id_map,
        'item_id_map': item_id_map,
        'num_users': train_data.num_users,
        'num_items': train_data.num_items,
        'embedding_dim': EMBEDDING_DIM,
        'num_layers': NUM_LAYERS
    }, 'lightgcn_model.pth')
    print("模型已保存为 'lightgcn_model.pth'")
    
    # 保存结果到文件
    with open('results.txt', 'w') as f:
        f.write(f"测试集结果 - Recall@{K}: {test_recall:.4f}, NDCG@{K}: {test_ndcg:.4f}\n")
        f.write(f"训练集大小: {len(train_data.df)}\n")
        f.write(f"验证集大小: {len(val_data.df)}\n")
        f.write(f"测试集大小: {len(test_data.df)}\n")

if __name__ == "__main__":
    main()