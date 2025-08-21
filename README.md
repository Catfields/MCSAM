# 放射学报告文本嵌入模块

## 功能描述

本模块实现了基于深度学习的放射学报告文本嵌入功能，使用Hugging Face Transformers框架和Bio_ClinicalBERT预训练模型，将放射学报告文本转换为2048维的词嵌入向量，便于与视觉特征进行多模态处理。

## 核心组件

### RadiologyReportTextEmbedder 类

主要功能：
- 加载Bio_ClinicalBERT预训练模型
- 处理放射学报告文本预处理
- 生成2048维文本嵌入向量
- 支持批量处理

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 记忆库模块 (Memory Bank)

#### 核心组件

##### 1. MemoryBank 类
用于存储跨模态疾病相关表示的记忆库，支持基于最优传输的主题嵌入初始化。

```python
from modules.memory_bank import MemoryBank

# 初始化记忆库
memory_bank = MemoryBank(
    memory_size=64,      # 记忆库容量 N^m
    feature_dim=512,     # 特征维度 D_M
    vocab_size=1000      # 词汇表大小 V_d
)

# 使用主题嵌入初始化（推荐）
topic_embeddings = torch.randn(64, 512)
word_embeddings = torch.randn(1000, 512)
memory_bank.initialize_with_topics(topic_embeddings, word_embeddings)

# 获取记忆库表示
memory_embeddings = memory_bank.get_memory_embeddings()
```

##### 2. TopicDistributionGenerator 类
从单词分布生成主题分布的MLP网络。

```python
from modules.memory_bank import TopicDistributionGenerator

# 初始化主题生成器
generator = TopicDistributionGenerator(
    vocab_size=1000,
    hidden_dims=[512, 256],
    num_topics=64,
    dropout_rate=0.3
)

# 从单词分布生成主题分布
word_distribution = torch.randn(1, 1000)
topic_distribution = generator(word_distribution)
```

##### 3. ReportProcessor 类
处理放射学报告文本的工具类。

```python
from modules.memory_bank import ReportProcessor

# 创建词汇表
vocab = {"chest": 0, "xray": 1, "normal": 2, "abnormal": 3}
processor = ReportProcessor(vocab)

# 处理报告
report = ["chest", "xray", "normal"]
t = processor.compute_word_occurrence(report)
hat_t = processor.normalize_to_distribution(t)
```

#### 完整初始化流程

```python
from modules.memory_bank import MemoryBankInitializer

# 创建初始化器
initializer = MemoryBankInitializer(
    vocab_size=1000,
    memory_size=64,
    feature_dim=512,
    vocab=vocab_dict
)

# 从报告集合初始化记忆库
memory_bank = initializer.initialize_from_reports(
    reports=report_list,           # 分词后的报告列表
    word_embeddings=word_emb,      # 预训练词嵌入
    num_epochs=10
)
```

### 基本使用

```python
from modules.word_embedding import RadiologyReportTextEmbedder

# 初始化嵌入器
embedder = RadiologyReportTextEmbedder(
    model_name="emilyalsentzer/Bio_ClinicalBERT",
    output_dim=2048,
    max_length=512
)

# 处理单条文本
report = "胸部CT扫描显示右肺下叶有一个8mm的结节"
embedding = embedder(report)
print(f"嵌入维度: {embedding.shape}")  # torch.Size([1, 2048])

# 处理批量文本
reports = [
    "胸部CT扫描显示右肺下叶有一个8mm的结节",
    "腹部MRI检查发现肝脏右叶有一个3cm的病灶",
    "头颅CT平扫未见明显异常"
]
batch_embeddings = embedder(reports)
print(f"批量嵌入维度: {batch_embeddings.shape}")  # torch.Size([3, 2048])
```

### 与视觉特征结合使用

```python
# 假设visual_features是从图像提取的2048维特征
visual_features = torch.randn(1, 2048)  # 示例视觉特征
text_features = embedder("胸部CT扫描显示右肺下叶有一个8mm的结节")

# 计算相似度
similarity = torch.cosine_similarity(visual_features, text_features)
print(f"文本-图像相似度: {similarity}")

# 特征拼接
combined_features = torch.cat([visual_features, text_features], dim=1)
print(f"拼接后特征维度: {combined_features.shape}")  # torch.Size([1, 4096])
```

## 模型配置

### 参数说明

- **model_name**: 预训练模型名称，默认为"emilyalsentzer/Bio_ClinicalBERT"
- **output_dim**: 输出嵌入维度，默认为2048以适配视觉特征
- **max_length**: 文本最大长度，BERT模型限制为512
- **device**: 运行设备，自动选择cuda或cpu

### 支持的预训练模型

- **emilyalsentzer/Bio_ClinicalBERT**: 专为医学文本优化的BERT模型（已本地部署）
- **microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract**: PubMedBERT
- **dmis-lab/biobert-v1.1**: BioBERT医学预训练模型

## 本地模型使用

本项目已预装Bio_ClinicalBERT模型到本地路径：
- **本地模型路径**: `./pretrained/emilyalsentzer/Bio_ClinicalBERT/`
- **模型大小**: ~440MB
- **无需网络**: 代码会自动使用本地模型，无需联网下载

### 验证本地模型

运行测试脚本验证模型加载：

```bash
python test_local_model.py
```

### 手动指定本地模型

如果需要使用其他本地模型，可以修改模型路径：

```python
# 修改word_embedding.py中的本地模型路径
local_model_path = "./pretrained/emilyalsentzer/Bio_ClinicalBERT"
```

## 文本预处理

模块自动执行以下文本预处理步骤：

1. **清理文本**: 移除多余空白字符和特殊符号
2. **分词处理**: 使用BERT分词器进行分词
3. **长度控制**: 自动截断或填充到指定长度
4. **编码转换**: 转换为模型所需的token IDs

## 保存和加载模型

```python
# 保存模型
embedder.save_model("radiology_text_embedder.pth")

# 加载模型
embedder = RadiologyReportTextEmbedder()
embedder.load_model("radiology_text_embedder.pth")
```

## 测试运行

可以直接运行模块进行测试：

```bash
python modules/word_embedding.py
```

## 注意事项

1. **首次运行**: 首次使用时会自动下载预训练模型，可能需要较长时间
2. **内存需求**: 建议使用GPU运行以获得更好的性能
3. **文本长度**: 超过512字符的文本会被自动截断
4. **医学术语**: 模型针对医学文本进行了优化，能更好地理解医学术语

## 性能优化

- **GPU加速**: 自动检测并使用可用的CUDA设备
- **批量处理**: 支持批量文本处理以提高效率
- **参数冻结**: 默认冻结BERT参数以减少内存使用

## 示例输出

```
正在初始化放射学报告文本嵌入器...
正在处理测试报告...
嵌入维度: 2048
输出形状: torch.Size([3, 2048])
设备: cuda
单条文本输出形状: torch.Size([1, 2048])

文本嵌入器测试成功！
```