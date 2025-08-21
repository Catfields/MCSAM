"""
放射学报告文本嵌入模块
基于Hugging Face Transformers和预训练医学语言模型实现放射报告文本的词嵌入转换
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os
from typing import List, Optional, Union


class RadiologyReportTextEmbedder(nn.Module):
    """
    放射学报告文本嵌入器
    
    使用Bio_ClinicalBERT预训练模型将放射学报告文本转换为词嵌入，
    输出维度适配2048维视觉特征，便于后续多模态处理。
    """
    
    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        output_dim: int = 2048,
        max_length: int = 512,
        device: Optional[str] = None
    ):
        """
        初始化文本嵌入器
        
        Args:
            model_name: 预训练模型名称，默认为Bio_ClinicalBERT
            output_dim: 输出嵌入维度，默认为2048以适配视觉特征
            max_length: 文本最大长度，BERT模型限制为512
            device: 运行设备，自动选择cuda或cpu
        """
        super().__init__()
        
        self.model_name = model_name
        self.output_dim = output_dim
        self.max_length = max_length
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 设置本地模型路径
        local_model_path = "./pretrained/emilyalsentzer/Bio_ClinicalBERT"
        
        # 验证本地模型是否存在
        if not os.path.exists(local_model_path):
            raise FileNotFoundError(
                f"本地模型未找到: {local_model_path}\n"
                f"请确保Bio_ClinicalBERT模型已下载到指定路径"
            )
        
        # 加载本地分词器和预训练模型
        try:
            print(f"正在加载本地模型: {local_model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)
            self.bert_model = AutoModel.from_pretrained(local_model_path, local_files_only=True)
            print("本地模型加载成功")
        except Exception as e:
            print(f"加载本地模型失败: {e}")
            print("请检查模型文件完整性")
            raise
        
        # 冻结BERT参数（可选，根据需求调整）
        for param in self.bert_model.parameters():
            param.requires_grad = False
            
        # 获取BERT隐藏层维度
        bert_hidden_dim = self.bert_model.config.hidden_size
        
        # 添加线性层适配输出维度
        self.projection_layer = nn.Linear(bert_hidden_dim, output_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        
        # 移动到指定设备
        self.to(self.device)
        
    def preprocess_text(self, texts: Union[str, List[str]]) -> dict:
        """
        文本预处理
        
        Args:
            texts: 输入文本或文本列表
            
        Returns:
            预处理后的tokenized输入
        """
        if isinstance(texts, str):
            texts = [texts]
            
        # 清理文本
        cleaned_texts = []
        for text in texts:
            # 移除多余空白字符
            text = " ".join(text.split())
            # 移除特殊字符（保留医学相关符号）
            text = text.replace('\n', ' ').replace('\r', ' ')
            text = text.strip()
            cleaned_texts.append(text)
        
        # 分词和编码
        encoded = self.tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return encoded
    
    def pool_embeddings(self, last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        对BERT输出进行池化，获取句子级别的嵌入
        
        Args:
            last_hidden_states: BERT最后一层隐藏状态 [batch_size, seq_len, hidden_dim]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            
        Returns:
            池化后的句子嵌入 [batch_size, hidden_dim]
        """
        # 使用mean pooling
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
        sum_embeddings = torch.sum(last_hidden_states * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        pooled_embeddings = sum_embeddings / sum_mask
        
        return pooled_embeddings
    
    def forward(self, texts: Union[str, List[str]]) -> torch.Tensor:
        """
        前向传播
        
        Args:
            texts: 输入文本或文本列表
            
        Returns:
            文本嵌入张量 [batch_size, output_dim]
        """
        # 预处理文本
        encoded = self.preprocess_text(texts)
        
        # 移动到设备
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # 获取BERT输出
        with torch.no_grad():
            bert_outputs = self.bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # 获取最后一层隐藏状态
        last_hidden_states = bert_outputs.last_hidden_state
        
        # 池化获取句子嵌入
        sentence_embeddings = self.pool_embeddings(last_hidden_states, attention_mask)
        
        # 投影到目标维度
        projected_embeddings = self.projection_layer(sentence_embeddings)
        projected_embeddings = self.activation(projected_embeddings)
        projected_embeddings = self.dropout(projected_embeddings)
        
        return projected_embeddings
    
    def get_embedding_dimension(self) -> int:
        """获取输出嵌入维度"""
        return self.output_dim
    
    def save_model(self, save_path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_name': self.model_name,
            'output_dim': self.output_dim,
            'max_length': self.max_length
        }, save_path)
    
    def load_model(self, load_path: str):
        """加载模型"""
        checkpoint = torch.load(load_path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])


# 使用示例和测试函数
def test_text_embedder():
    """测试文本嵌入器"""
    print("正在初始化放射学报告文本嵌入器...")
    embedder = RadiologyReportTextEmbedder()
    
    # 测试用放射学报告
    test_reports = [
        "胸部CT扫描显示右肺下叶有一个8mm的结节，边界清晰，无明显钙化。",
        "腹部MRI检查发现肝脏右叶有一个3cm的病灶，T1WI低信号，T2WI高信号，考虑血管瘤。",
        "头颅CT平扫未见明显异常，脑实质密度均匀，脑室系统对称，中线结构居中。"
    ]
    
    print("正在处理测试报告...")
    embeddings = embedder(test_reports)
    
    print(f"嵌入维度: {embedder.get_embedding_dimension()}")
    print(f"输出形状: {embeddings.shape}")
    print(f"设备: {embedder.device}")
    
    # 测试单条文本
    single_embedding = embedder("正常胸部X光片")
    print(f"单条文本输出形状: {single_embedding.shape}")
    
    return embeddings


if __name__ == "__main__":
    # 运行测试
    try:
        test_embeddings = test_text_embedder()
        print("\n文本嵌入器测试成功！")
    except Exception as e:
        print(f"测试失败: {e}")