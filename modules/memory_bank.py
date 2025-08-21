"""
记忆库构建及基于最优传输的初始化流程
基于论文描述实现记忆库(MemoryBank)和主题分布生成，支持从放射学报告初始化记忆库
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from collections import Counter
import math


class MemoryBank(nn.Module):
    """
    记忆库类，用于存储跨模态疾病相关表示
    
    功能：
    1. 支持可配置的容量 N^m 和特征维度 D_M
    2. 提供基于主题嵌入的初始化方法
    3. 支持随机初始化的对比
    4. 实现记忆库的动态更新机制
    """
    
    def __init__(
        self,
        memory_size: int,
        feature_dim: int,
        vocab_size: int,
        device: Optional[str] = None
    ):
        """
        初始化记忆库
        
        Args:
            memory_size: 记忆库容量 N^m（主题数）
            feature_dim: 特征维度 D_M
            vocab_size: 词汇表大小 V_d
            device: 计算设备
        """
        super().__init__()
        
        self.memory_size = memory_size
        self.feature_dim = feature_dim
        self.vocab_size = vocab_size
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 记忆库存储：主题嵌入矩阵 [N^m, D_M]
        self.memory_embeddings = nn.Parameter(
            torch.randn(memory_size, feature_dim) * 0.02
        )
        
        # 主题到词汇的映射权重 [V_d, N^m]
        self.topic_to_vocab = nn.Parameter(
            torch.randn(vocab_size, memory_size) * 0.02
        )
        
        # 初始化标志
        self._is_initialized = False
        
        # 移动到指定设备
        self.to(self.device)
    
    def initialize_with_topics(
        self,
        topic_embeddings: torch.Tensor,
        word_embeddings: torch.Tensor,
        epsilon: float = 1e-8
    ) -> None:
        """
        使用学到的主题嵌入初始化记忆库
        
        优势：
        1. 避免随机初始化的不稳定问题
        2. 利用报告中的语义信息
        3. 提供更合理的初始表示
        
        Args:
            topic_embeddings: 主题嵌入 [N^m, D_M]
            word_embeddings: 词汇嵌入 [V_d, D_M]
            epsilon: 数值稳定性常数
        """
        if topic_embeddings.shape != (self.memory_size, self.feature_dim):
            raise ValueError(
                f"主题嵌入维度不匹配: 期望 {(self.memory_size, self.feature_dim)}, "
                f"实际 {topic_embeddings.shape}"
            )
        
        # 使用主题嵌入初始化记忆库
        with torch.no_grad():
            self.memory_embeddings.data = topic_embeddings.clone()
            
            # 计算主题到词汇的映射
            # 使用余弦相似度作为初始权重
            word_norm = F.normalize(word_embeddings, p=2, dim=1)
            topic_norm = F.normalize(topic_embeddings, p=2, dim=1)
            
            # 计算相似度矩阵 [V_d, N^m]
            similarity_matrix = torch.mm(word_norm, topic_norm.t())
            
            # 使用softmax归一化
            self.topic_to_vocab.data = F.softmax(similarity_matrix / 0.1, dim=1)
        
        self._is_initialized = True
        print(f"记忆库已使用主题嵌入初始化完成")
    
    def random_initialize(self) -> None:
        """随机初始化记忆库（用于对比实验）"""
        nn.init.xavier_uniform_(self.memory_embeddings)
        nn.init.xavier_uniform_(self.topic_to_vocab)
        self._is_initialized = True
        print("记忆库已随机初始化")
    
    def get_memory_embeddings(self) -> torch.Tensor:
        """获取记忆库嵌入"""
        return self.memory_embeddings
    
    def get_topic_distribution(self) -> torch.Tensor:
        """获取主题分布"""
        return F.softmax(self.topic_to_vocab, dim=1)
    
    def is_initialized(self) -> bool:
        """检查记忆库是否已初始化"""
        return self._is_initialized


class TopicDistributionGenerator(nn.Module):
    """
    主题分布生成器
    
    功能：
    1. 从单词出现次数生成主题分布
    2. 使用带Dropout的MLP网络
    3. 输出softmax归一化的概率分布
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_dims: List[int] = [512, 256],
        num_topics: int = 64,
        dropout_rate: float = 0.3,
        device: Optional[str] = None
    ):
        """
        初始化主题分布生成器
        
        Args:
            vocab_size: 词汇表大小 V_d
            hidden_dims: MLP隐藏层维度列表
            num_topics: 主题数 N^m
            dropout_rate: Dropout概率
            device: 计算设备
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 构建MLP网络
        layers = []
        prev_dim = vocab_size
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, num_topics))
        
        self.mlp = nn.Sequential(*layers)
        
        # 温度参数用于softmax
        self.temperature = nn.Parameter(torch.ones(1))
        
        self.to(self.device)
    
    def forward(self, word_distribution: torch.Tensor) -> torch.Tensor:
        """
        前向传播：从单词分布生成主题分布
        
        Args:
            word_distribution: 归一化的单词分布 [batch_size, vocab_size]
            
        Returns:
            主题分布 [batch_size, num_topics]
        """
        # MLP处理
        logits = self.mlp(word_distribution)
        
        # 使用温度控制的softmax
        topic_distribution = F.softmax(logits / self.temperature, dim=1)
        
        return topic_distribution


class ReportProcessor:
    """
    报告处理工具类
    
    功能：
    1. 计算单词出现次数 t
    2. 归一化得到分布 \hat{t}
    3. 构建最优传输代价矩阵
    """
    
    def __init__(self, vocab: Dict[str, int]):
        """
        初始化报告处理器
        
        Args:
            vocab: 词汇表映射 {word: index}
        """
        self.vocab = vocab
        self.vocab_size = len(vocab)
    
    def compute_word_occurrence(self, tokens: List[str]) -> np.ndarray:
        """
        计算单词出现次数 t
        
        Args:
            tokens: 分词后的单词列表
            
        Returns:
            单词出现次数数组 [vocab_size]
        """
        word_counts = Counter()
        
        # 统计单词出现次数
        for token in tokens:
            if token in self.vocab:
                word_counts[token] += 1
        
        # 构建数组
        t = np.zeros(self.vocab_size)
        for word, count in word_counts.items():
            idx = self.vocab[word]
            t[idx] = count
        
        return t
    
    def normalize_to_distribution(self, t: np.ndarray) -> np.ndarray:
        """
        归一化得到分布 \hat{t}
        
        Args:
            t: 单词出现次数 [vocab_size]
            
        Returns:
            归一化分布 \hat{t} [vocab_size]
        """
        t_sum = t.sum()
        if t_sum == 0:
            # 处理全零情况
            hat_t = np.ones(self.vocab_size) / self.vocab_size
        else:
            hat_t = t / t_sum
        
        return hat_t
    
    def build_cost_matrix(
        self,
        word_embeddings: torch.Tensor,
        topic_embeddings: torch.Tensor,
        metric: str = "cosine"
    ) -> torch.Tensor:
        """
        构建最优传输代价矩阵 P
        
        Args:
            word_embeddings: 词嵌入 [V_d, D_M]
            topic_embeddings: 主题嵌入 [N^m, D_M]
            metric: 距离度量方式
            
        Returns:
            代价矩阵 [V_d, N^m]
        """
        if metric == "cosine":
            # 使用余弦距离
            word_norm = F.normalize(word_embeddings, p=2, dim=1)
            topic_norm = F.normalize(topic_embeddings, p=2, dim=1)
            
            # 计算余弦相似度
            similarity = torch.mm(word_norm, topic_norm.t())  # [V_d, N^m]
            
            # 转换为距离（余弦距离 = 1 - 余弦相似度）
            cost_matrix = 1 - similarity
        elif metric == "euclidean":
            # 使用欧氏距离
            cost_matrix = torch.cdist(word_embeddings, topic_embeddings, p=2)
        else:
            raise ValueError(f"不支持的距离度量: {metric}")
        
        return cost_matrix


class MemoryBankInitializer:
    """
    记忆库初始化器
    
    功能：协调整个初始化流程
    """
    
    def __init__(
        self,
        vocab_size: int,
        memory_size: int,
        feature_dim: int,
        vocab: Dict[str, int],
        device: Optional[str] = None
    ):
        """
        初始化记忆库初始化器
        
        Args:
            vocab_size: 词汇表大小 V_d
            memory_size: 记忆库容量 N^m
            feature_dim: 特征维度 D_M
            vocab: 词汇表映射
            device: 计算设备
        """
        self.vocab_size = vocab_size
        self.memory_size = memory_size
        self.feature_dim = feature_dim
        self.vocab = vocab
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化各组件
        self.memory_bank = MemoryBank(memory_size, feature_dim, vocab_size, device)
        self.topic_generator = TopicDistributionGenerator(vocab_size, num_topics=memory_size, device=device)
        self.report_processor = ReportProcessor(vocab)
        
    def initialize_from_reports(
        self,
        reports: List[List[str]],
        word_embeddings: torch.Tensor,
        num_epochs: int = 10,
        learning_rate: float = 1e-3
    ) -> MemoryBank:
        """
        从报告集合初始化记忆库
        
        Args:
            reports: 报告列表，每个报告是分词后的单词列表
            word_embeddings: 预训练词嵌入 [V_d, D_M]
            num_epochs: 训练轮数
            learning_rate: 学习率
            
        Returns:
            初始化后的记忆库
        """
        print("开始从报告初始化记忆库...")
        
        # 1. 处理所有报告
        word_distributions = []
        for report in reports:
            t = self.report_processor.compute_word_occurrence(report)
            hat_t = self.report_processor.normalize_to_distribution(t)
            word_distributions.append(hat_t)
        
        word_distributions = np.array(word_distributions)
        word_distributions = torch.FloatTensor(word_distributions).to(self.device)
        
        # 2. 训练主题分布生成器
        optimizer = torch.optim.Adam(self.topic_generator.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            # 前向传播
            topic_distributions = self.topic_generator(word_distributions)
            
            # 使用主题分布重建词分布
            reconstructed = torch.mm(topic_distributions, self.memory_bank.topic_to_vocab.t())
            loss = F.mse_loss(reconstructed, word_distributions)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if epoch % 2 == 0:
                print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
        
        # 3. 生成主题嵌入
        with torch.no_grad():
            # 使用主题分布的权重平均词嵌入来生成主题嵌入
            topic_distributions = self.topic_generator(word_distributions)
            
            # 计算每个主题的加权平均词嵌入
            topic_embeddings = []
            for topic_idx in range(self.memory_size):
                # 获取该主题在所有报告中的权重
                topic_weights = topic_distributions[:, topic_idx]  # [batch_size]
                
                # 计算加权平均词嵌入
                weighted_words = word_distributions * topic_weights.unsqueeze(1)  # [batch_size, vocab_size]
                topic_word_dist = weighted_words.sum(dim=0) / topic_weights.sum()  # [vocab_size]
                
                # 使用词嵌入生成主题嵌入
                topic_emb = torch.mm(topic_word_dist.unsqueeze(0), word_embeddings)  # [1, D_M]
                topic_embeddings.append(topic_emb.squeeze(0))
            
            topic_embeddings = torch.stack(topic_embeddings)  # [N^m, D_M]
        
        # 4. 初始化记忆库
        self.memory_bank.initialize_with_topics(topic_embeddings, word_embeddings)
        
        print("记忆库初始化完成")
        return self.memory_bank


def create_mock_data():
    """创建模拟数据用于测试"""
    vocab_size = 1000
    memory_size = 64
    feature_dim = 512
    
    # 创建词汇表
    vocab = {f"word_{i}": i for i in range(vocab_size)}
    
    # 创建模拟报告
    reports = []
    for i in range(50):
        report = [f"word_{np.random.randint(0, vocab_size)}" for _ in range(np.random.randint(5, 20))]
        reports.append(report)
    
    # 创建模拟词嵌入
    word_embeddings = torch.randn(vocab_size, feature_dim)
    
    return vocab, reports, word_embeddings


def demonstrate_usage():
    """演示完整的使用流程"""
    print("=" * 60)
    print("记忆库初始化演示")
    print("=" * 60)
    
    # 创建模拟数据
    vocab, reports, word_embeddings = create_mock_data()
    
    print(f"词汇表大小: {len(vocab)}")
    print(f"报告数量: {len(reports)}")
    print(f"词嵌入维度: {word_embeddings.shape}")
    
    # 初始化记忆库初始化器
    initializer = MemoryBankInitializer(
        vocab_size=len(vocab),
        memory_size=64,
        feature_dim=512,
        vocab=vocab
    )
    
    # 初始化记忆库
    memory_bank = initializer.initialize_from_reports(
        reports=reports,
        word_embeddings=word_embeddings,
        num_epochs=5
    )
    
    # 验证初始化结果
    memory_embeddings = memory_bank.get_memory_embeddings()
    print(f"\n记忆库嵌入形状: {memory_embeddings.shape}")
    print(f"记忆库初始化状态: {memory_bank.is_initialized()}")
    
    return memory_bank


if __name__ == "__main__":
    try:
        memory_bank = demonstrate_usage()
        print("\n🎉 记忆库初始化演示成功！")
    except Exception as e:
        print(f"演示失败: {e}")
        import traceback
        traceback.print_exc()