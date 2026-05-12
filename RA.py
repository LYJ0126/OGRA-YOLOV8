import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class StarShapedAttention(nn.Module):
    def __init__(self, in_channels, max_length=7, gap=2, fusion_method='weighted', use_activation=True):
        """
        四角星形注意力机制
        
        Args:
            in_channels: 输入特征图的通道数
            max_length: 池化核的最大长度，必须是奇数以确保对称性
            gap: 池化核尺寸变化的步长
            fusion_method: 融合方法，'average'或'weighted'
            use_activation: 是否使用激活函数
        """
        super(StarShapedAttention, self).__init__()
        
        # 参数验证
        assert max_length % 2 == 1, "max_length必须是奇数"
        assert (max_length - 1) % gap == 0, "(max_length-1)必须能被gap整除"
        
        self.in_channels = in_channels
        self.max_length = max_length
        self.gap = gap
        self.fusion_method = fusion_method
        self.use_activation = use_activation
        
        # 计算池化核序列
        self.kernel_sizes = self._generate_kernel_sizes()
        self.num_kernels = len(self.kernel_sizes)
        
        # 创建池化层
        self.pooling_layers = nn.ModuleList()
        for h, w in self.kernel_sizes:
            # 为每个核创建分离的池化层以确保梯度独立计算
            self.pooling_layers.append(nn.AvgPool2d(kernel_size=(h, w), stride=1))
        
        # 根据融合方法设置可学习参数
        if self.fusion_method == 'weighted':
            # 使用可学习权重加权融合
            self.weights = nn.Parameter(torch.ones(self.num_kernels) / self.num_kernels)
        else:
            # 平均融合，无需参数
            self.weights = None
        
        # 可选激活函数
        if self.use_activation:
            self.activation = nn.ReLU(inplace=True)
        else:
            self.activation = None
            
        # 注意力分数归一化
        self.softmax = nn.Softmax(dim=1)
        
    def _generate_kernel_sizes(self):
        """生成池化核尺寸序列"""
        kernel_sizes = []
        n_steps = (self.max_length - 1) // self.gap
        
        # 生成从 (1, max_length) 到 (max_length, 1) 的序列
        for i in range(n_steps + 1):
            h = 1 + i * self.gap
            w = self.max_length - i * self.gap
            kernel_sizes.append((h, w))
                
        return kernel_sizes
    
    def _calculate_padding(self, kernel_size):
        """计算保持特征图尺寸不变的padding值"""
        h, w = kernel_size
        pad_h = (h - 1) // 2
        pad_w = (w - 1) // 2
        return pad_h, pad_w
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, channels, height, width]
            
        Returns:
            应用注意力后的输出，形状与输入相同
        """
        batch_size, channels, height, width = x.shape
        device = x.device
        
        # 存储各池化核的输出
        pooled_outputs = []
        
        # 对每个池化核进行处理
        for i, kernel_size in enumerate(self.kernel_sizes):
            # 计算padding
            pad_h, pad_w = self._calculate_padding(kernel_size)
            
            # 应用padding
            padded_x = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode='constant', value=0)
            
            # 应用池化
            pooled = self.pooling_layers[i](padded_x)
            
            #print(f"Kernel size: {kernel_size}, Pooled shape: {pooled.shape}")
            
            # 确保输出尺寸与输入相同（处理边界情况）
            if pooled.shape[2:] != x.shape[2:]:
                pooled = F.interpolate(pooled, size=(height, width), mode='bilinear', align_corners=False)
            
            pooled_outputs.append(pooled)
        
        # 合并所有池化输出
        stacked = torch.stack(pooled_outputs, dim=0)  # [num_kernels, batch, channels, h, w]
        
        # 融合策略
        if self.fusion_method == 'average':
            # 平均融合
            combined = torch.mean(stacked, dim=0)
        else:
            # 加权融合
            weights = F.softmax(self.weights, dim=0)  # 归一化权重
            weights = weights.view(-1, 1, 1, 1, 1)  # 调整形状以进行广播
            combined = torch.sum(weights * stacked, dim=0)
        
        # 应用激活函数（可选）
        if self.activation is not None:
            combined = self.activation(combined)
            
        # 计算注意力分数 (0-1之间)
        attention_scores = self.softmax(combined)
        
        # 应用注意力：将注意力分数与原始输入相乘
        output = x * attention_scores
        
        return output