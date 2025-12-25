import os
import re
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
DATA_PATH = r"./ciaodvd"

# 超参数
EMBEDDING_DIM = 128
NUM_LAYERS = 2
LEARNING_RATE = 0.003
EPOCHS = 150
BATCH_SIZE = 1024
K = 10

# 设备设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 1. 数据加载与预处理（适配CiaoDVD数据集格式）
def load_and_preprocess_data(data_path):
    """加载CiaoDVD数据集"""
    print("加载CiaoDVD数据集...")
    
    # 检查文件路径
    rating_file = os.path.join(data_path, 'ratings.txt')
    if not os.path.exists(rating_file):
        # 尝试其他可能的文件名
        possible_files = ['ratings.txt', 'rating.txt', 'ratings.csv', 'ratings.dat', 'DVDs.txt']
        for file in possible_files:
            file_path = os.path.join(data_path, file)
            if os.path.exists(file_path):
                rating_file = file_path
                print(f"找到评分文件: {file_path}")
                break
        else:
            raise FileNotFoundError(f"在 {data_path} 目录下未找到评分文件")
    
    print(f"\n=== Ratings.txt 解析调试 ===")
    
    # 读取文件
    with open(rating_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"文件总行数: {len(lines)}")
    
    # 解析ratings数据
    ratings_data = []
    print("\n前10行解析结果:")
    for i, line in enumerate(lines[:10]):
        line = line.strip()
        print(f"\n行 {i+1} 原始内容: '{line}'")
        
        if not line:
            print("  -> 空行，跳过")
            continue
        
        # 使用逗号分割
        parts = line.split(',')
        print(f"  分割为 {len(parts)} 部分: {parts}")
        
        if len(parts) < 6:
            # 填充缺失字段
            original_len = len(parts)
            parts += [''] * (6 - len(parts))
            print(f"  填充后 {len(parts)} 部分: {parts}")
        
        try:
            # 根据你的示例，字段位置：user_id=0, item_id=1, rating=4
            user_id = int(parts[0])
            item_id = int(parts[1])
            rating = float(parts[4])
            
            rating_entry = {
                'user_id': user_id,
                'item_id': item_id,
                'rating': rating,
            }
            ratings_data.append(rating_entry)
            print(f"  解析成功 -> 用户ID: {user_id}, 物品ID: {item_id}, 评分: {rating}")
        except Exception as e:
            print(f"  解析失败: {e}")
            continue
    
    # 继续解析剩余数据（不打印调试信息）
    print("\n解析剩余数据...")
    for line in tqdm(lines[10:], desc="解析文件"):
        line = line.strip()
        if not line:
            continue
        
        parts = line.split(',')
        if len(parts) < 6:
            # 填充缺失字段
            parts += [''] * (6 - len(parts))
        
        try:
            user_id = int(parts[0])
            item_id = int(parts[1])
            rating = float(parts[4])
            
            ratings_data.append({
                'user_id': user_id,
                'item_id': item_id,
                'rating': rating
            })
        except:
            # 跳过解析失败的行
            continue
    
    # 创建DataFrame
    ratings = pd.DataFrame(ratings_data)
    print(f"\n=== 数据统计 ===")
    print(f"总解析行数: {len(ratings)}")
    print(f"用户数量: {ratings['user_id'].nunique()}")
    print(f"物品数量: {ratings['item_id'].nunique()}")
    print(f"评分范围: {ratings['rating'].min()} - {ratings['rating'].max()}")
    
    if len(ratings) == 0:
        raise ValueError("没有成功解析任何数据")
    
    # 查看前几行数据
    print(f"\n前5行数据:")
    for i in range(min(5, len(ratings))):
        row = ratings.iloc[i]
        print(f"  第{i+1}行: 用户ID={row['user_id']}, 物品ID={row['item_id']}, 评分={row['rating']}")
    
    # 数据过滤
    print("\n=== 数据过滤 ===")
    original_size = len(ratings)
    
    # 保留评分>=3的作为正样本（CiaoDVD通常是1-5评分）
    ratings = ratings[ratings['rating'] >= 3].reset_index(drop=True)
    print(f"正样本数量: {len(ratings)} (过滤了 {original_size - len(ratings)} 个低评分样本)")
    
    # 过滤掉交互次数太少的用户和物品
    min_user_interactions = 3  # CiaoDVD数据可能稀疏，设置较低阈值
    min_item_interactions = 3
    
    user_counts = ratings['user_id'].value_counts()
    item_counts = ratings['item_id'].value_counts()
    
    # 保留至少有min_user_interactions次交互的用户
    valid_users = user_counts[user_counts >= min_user_interactions].index
    ratings = ratings[ratings['user_id'].isin(valid_users)]
    
    # 保留至少有min_item_interactions次交互的物品
    valid_items = item_counts[item_counts >= min_item_interactions].index
    ratings = ratings[ratings['item_id'].isin(valid_items)]
    
    print(f"过滤后数据数量: {len(ratings)}")
    print(f"过滤后用户数量: {ratings['user_id'].nunique()}")
    print(f"过滤后物品数量: {ratings['item_id'].nunique()}")
    
    if len(ratings) == 0:
        raise ValueError("过滤后没有剩余数据，请调整过滤条件")
    
    # 为用户和物品分配连续ID（从0开始）
    unique_users = sorted(ratings['user_id'].unique())
    unique_items = sorted(ratings['item_id'].unique())
    
    user_id_map = {uid: i for i, uid in enumerate(unique_users)}
    item_id_map = {iid: i for i, iid in enumerate(unique_items)}
    
    num_users = len(unique_users)
    num_items = len(unique_items)
    
    # 映射ID
    ratings['user_id'] = ratings['user_id'].map(user_id_map)
    ratings['item_id'] = ratings['item_id'].map(item_id_map)
    
    # 添加模拟时间戳（按原始顺序）
    ratings['timestamp'] = range(len(ratings))
    
    # 按时间戳排序（模拟的时间戳就是原始顺序）
    ratings = ratings.sort_values('timestamp').reset_index(drop=True)
    
    # 分割训练集、验证集和测试集
    print("\n=== 数据分割 ===")
    train_val, test = train_test_split(ratings, test_size=0.1, shuffle=False, random_state=seed)
    train, val = train_test_split(train_val, test_size=1/9, shuffle=False, random_state=seed)  # 80:10:10
    
    print(f"训练集: {len(train)} 条交互")
    print(f"验证集: {len(val)} 条交互")
    print(f"测试集: {len(test)} 条交互")
    
    # 检查是否有重叠
    train_pairs = set(zip(train['user_id'], train['item_id']))
    val_pairs = set(zip(val['user_id'], val['item_id']))
    test_pairs = set(zip(test['user_id'], test['item_id']))
    
    overlap_train_val = len(train_pairs & val_pairs)
    overlap_train_test = len(train_pairs & test_pairs)
    overlap_val_test = len(val_pairs & test_pairs)
    
    if overlap_train_val > 0:
        print(f"警告：训练集与验证集有 {overlap_train_val} 个重叠样本")
    if overlap_train_test > 0:
        print(f"警告：训练集与测试集有 {overlap_train_test} 个重叠样本")
    if overlap_val_test > 0:
        print(f"警告：验证集与测试集有 {overlap_val_test} 个重叠样本")
    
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
    
    print(f"\n=== 数据统计总结 ===")
    print(f"用户总数: {num_users}")
    print(f"物品总数: {num_items}")
    print(f"训练集交互数: {len(train)}")
    print(f"验证集交互数: {len(val)}")
    print(f"测试集交互数: {len(test)}")
    print(f"用户平均交互数: {len(ratings) / num_users:.2f}")
    print(f"物品平均交互数: {len(ratings) / num_items:.2f}")
    
    return train_data, val_data, test_data, user_id_map, item_id_map

# 2. LightGCN模型（保持不变）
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

# 3. BPR损失函数（保持不变）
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

        # 计算物品流行度
        self.item_counts = np.bincount(self.items, minlength=num_items)
        
        # 选择负样本时，从所有物品中采样
        self.all_items = np.arange(num_items)
        
        # 计算采样权重（根据流行度）
        popularity_weights = self.item_counts + 1  # 加1平滑
        self.popularity_weights = popularity_weights / popularity_weights.sum()

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        user = self.users[idx]
        positive_item = self.items[idx]

        user_pos = self.user_items.get(user, set())
        
        # 采样负样本
        max_attempts = 100
        for attempt in range(max_attempts):
            # 根据流行度采样负样本
            negative_item = np.random.choice(self.all_items, p=self.popularity_weights)
            if negative_item not in user_pos:
                break
        else:
            # 如果尝试多次都失败，随机选择一个
            while True:
                negative_item = np.random.randint(0, self.num_items)
                if negative_item not in user_pos:
                    break

        return user, positive_item, negative_item

# 5. 评估指标计算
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

# 6. 训练函数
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

        if (epoch+1) % 5 == 0:  # 每5个epoch评估一次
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
    plt.savefig('lightgcn_ciaodvd_metrics.png', dpi=300)
    plt.show()

    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model

# 主函数
def main():
    print("="*60)
    print("CiaoDVD数据集上的LightGCN推荐系统")
    print("="*60)
    
    
    print("\n1. 加载和预处理数据...")
    train_data, val_data, test_data, user_id_map, item_id_map = load_and_preprocess_data(DATA_PATH)
    print(f"\n数据加载完成 - 用户数: {train_data.num_users}, 物品数: {train_data.num_items}")
    print(f"训练集: {len(train_data.df)}, 验证集: {len(val_data.df)}, 测试集: {len(test_data.df)}")
        
    print("\n2. 创建数据加载器...")
    train_dataset = InteractionDataset(train_data.df, train_data.num_users, train_data.num_items)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    print(f"训练批次大小: {BATCH_SIZE}, 总批次: {len(train_loader)}")
      
    print("\n3. 初始化模型...")
    model = LightGCN(train_data.num_users, train_data.num_items, EMBEDDING_DIM, NUM_LAYERS).to(device)
    criterion = BPRLoss(reg_weight=1e-5)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True)
    print(f"模型参数: 嵌入维度={EMBEDDING_DIM}, 层数={NUM_LAYERS}, 学习率={LEARNING_RATE}")
        
    print("\n4. 开始训练模型...")
    best_model = train(model, train_loader, train_data, val_data, optimizer, criterion, scheduler, EPOCHS, K)
        
    print("\n5. 在测试集上评估模型...")
    # 测试集评估：过滤训练集和验证集中的所有交互
    test_recall, test_ndcg = calculate_metrics(
        best_model, test_data, 
        train_data=train_data, 
        val_data=val_data, 
        k=K, 
        mode='test'
    )
    print(f"\n测试集结果 - Recall@{K}: {test_recall:.4f}, NDCG@{K}: {test_ndcg:.4f}")
        
    print("\n6. 保存模型和结果...")
    # 保存模型
    model_info = {
        'model_state_dict': best_model.state_dict(),
        'user_id_map': user_id_map,
        'item_id_map': item_id_map,
        'num_users': train_data.num_users,
        'num_items': train_data.num_items,
        'embedding_dim': EMBEDDING_DIM,
        'num_layers': NUM_LAYERS,
        'test_recall': test_recall,
        'test_ndcg': test_ndcg
    }
       
    torch.save(model_info, 'lightgcn_ciaodvd_model.pth')
    print("模型已保存为 'lightgcn_ciaodvd_model.pth'")
        
    # 保存结果到文件
    with open('ciaodvd_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("CiaoDVD数据集LightGCN推荐系统结果\n")
        f.write("="*60 + "\n\n")
        f.write(f"测试集结果 - Recall@{K}: {test_recall:.4f}, NDCG@{K}: {test_ndcg:.4f}\n\n")
        f.write("数据统计:\n")
        f.write(f"- 用户数量: {train_data.num_users}\n")
        f.write(f"- 物品数量: {train_data.num_items}\n")
        f.write(f"- 训练集大小: {len(train_data.df)}\n")
        f.write(f"- 验证集大小: {len(val_data.df)}\n")
        f.write(f"- 测试集大小: {len(test_data.df)}\n\n")
        f.write("超参数设置:\n")
        f.write(f"- 嵌入维度: {EMBEDDING_DIM}\n")
        f.write(f"- 层数: {NUM_LAYERS}\n")
        f.write(f"- 学习率: {LEARNING_RATE}\n")
        f.write(f"- 训练轮数: {EPOCHS}\n")
        f.write(f"- 批次大小: {BATCH_SIZE}\n")
        f.write(f"- Top-K: {K}\n")
        f.write(f"- 正则化权重: 1e-5\n")
        
    print("结果已保存到 'ciaodvd_results.txt'")
    print("\n" + "="*60)
    print("CiaoDVD数据集实验完成！")
    print("="*60)
        



if __name__ == "__main__":
    main()