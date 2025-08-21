import torch
import torch.nn as nn
from torchvision import models
import os

class VisualFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super(VisualFeatureExtractor, self).__init__()
        
        # 加载预训练的 ResNet50 模型结构
        self.model = models.resnet50(pretrained=False)
        
        # 如果有本地预训练模型，则加载它
        if pretrained:
            pretrained_path = "/home/y530/handsome/MCSAM/pretrained/medclip-ResNet/pytorch_model.bin"
            if os.path.exists(pretrained_path):
                try:
                    # 加载本地预训练权重
                    state_dict = torch.load(pretrained_path, map_location='cpu')
                    # 过滤掉不匹配的键
                    model_dict = self.model.state_dict()
                    filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict}
                    model_dict.update(filtered_dict)
                    self.model.load_state_dict(model_dict)
                    print(f"成功加载本地预训练模型: {pretrained_path}")
                except Exception as e:
                    print(f"加载本地预训练模型失败: {e}，使用默认权重")
                    # 如果加载失败，使用ImageNet预训练权重
                    self.model = models.resnet50(pretrained=True)
            else:
                print(f"本地预训练模型文件不存在: {pretrained_path}，使用ImageNet预训练权重")
                self.model = models.resnet50(pretrained=True)
        
        # 移除最后的全连接层
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        # 将模型设置为评估模式
        self.model.eval()

    def forward(self, x):
        """
        前向传播方法
        :param x: 输入的放射学图像张量，形状为 (R, H, W, C)
        :return: 提取的特征张量，形状为 (R, D)
        """
        # 调整输入形状为 (R, C, H, W)
        x = x.permute(0, 3, 1, 2)
        with torch.no_grad():
            # 通过模型提取特征
            features = self.model(x)
        # 将特征张量展平为 (R, D)
        features = features.view(features.size(0), -1)
        return features

# 示例用法
if __name__ == "__main__":
    # 创建模型实例
    extractor = VisualFeatureExtractor()
    # 创建一个随机输入张量，形状为 (R, H, W, C)
    input_tensor = torch.randn(8, 224, 224, 3)  # 例如 8 张 224x224 的 RGB 图像
    # 提取特征
    output_features = extractor(input_tensor)
    print("提取的特征形状:", output_features.shape)  # 应该是 (8, 2048)