import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


import logging
logger = logging.getLogger(__name__)
USE_FLASH_ATTN = False
try:
    import torch
    #print(f"PyTorch版本: {torch.__version__}")
    #print(f"CUDA是否可用: {torch.cuda.is_available()}")  # 必须输出True
    #print(f"GPU计算能力: {torch.cuda.get_device_capability()}")  # 必须为 (8,6)
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:  # Ampere or newer
        #print('here')
        from flash_attn.flash_attn_interface import flash_attn_func
        #print('here2')
        USE_FLASH_ATTN = True
    else:
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        logger.warning("FlashAttention is not available on this device. Using scaled_dot_product_attention instead.")
except Exception:
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    logger.warning("FlashAttention is not available on this device. Using scaled_dot_product_attention instead.")

class Overlapping_GridAttn(nn.Module):
    def __init__(self, dim, num_heads, area=1):
        super().__init__()
        self.area = area
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        all_head_dim = self.head_dim * num_heads

        self.qk = Conv(dim, all_head_dim * 2, 1, act=False)
        self.v = Conv(dim, all_head_dim, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 5, 1, 2, g=dim, act=False)  # 隐式位置编码
        self.fusion_weights = nn.Parameter(torch.ones(4))  # 可学习融合权重

    def get_splits(self, area):
        """计算网格划分参数 (h_split, w_split)"""
        h_split = int(math.sqrt(area))
        while h_split > 0 and area % h_split != 0:
            h_split -= 1
        w_split = area // h_split
        return h_split, w_split
    
    def get_offset_grids(self, H, W):
        """生成四种偏移网格参数"""
        h_split, w_split = self.get_splits(self.area)
        grid_h = H // h_split
        grid_w = W // w_split
        #print('h_split:', h_split)
        #print('w_split:', w_split)
        #print('grid_h:', grid_h)
        #print('grid_w:', grid_w)
        assert grid_h > 0 and grid_w > 0, "Cannot divide the feature map into grids."
        #assert grid_h % 2 == 0 and grid_w % 2 == 0, "Grid size must be even."
        offsets = [
            #(0, 0),         # 原始划分
            (0, grid_w//2),  # 右移
            (grid_h//2, 0),  # 下移
            (grid_h//2, grid_w//2)  # 右下移
        ]
        return offsets, (grid_h, grid_w)
    
    def process_input(self, x, h_split, w_split, area):
        B, C, H, W = x.shape
        N = H * W
        #print("input x.shape:", x.shape)
        #print('N:', N)
        # 生成QK和V
        qk = self.qk(x).flatten(2).transpose(1, 2)  # (B, H*W, 2C)
        v = self.v(x)
        pp = self.pe(v)  # 位置编码增强
        #print("pp.shape:", pp.shape)
        v = v.flatten(2).transpose(1, 2)  # (B, H*W, C)

        # 网格划分逻辑
        if area > 1:
            assert H % h_split == 0 and W % w_split == 0, "无法等分高或宽"
            
            # 将特征图划分为h_split * w_split网格
            qk = qk.view(B, H, W, -1)
            qk = qk.view(B, h_split, H//h_split, w_split, W//w_split, -1)
            qk = qk.permute(0, 1, 3, 2, 4, 5).contiguous()  # 合并网格维度到Batch
            qk = qk.view(B * area, (H//h_split)*(W//w_split), -1)

            v = v.view(B, H, W, -1)
            v = v.view(B, h_split, H//h_split, w_split, W//w_split, -1)
            v = v.permute(0, 1, 3, 2, 4, 5).contiguous()
            v = v.view(B * area, (H//h_split)*(W//w_split), -1)
            B, N, _ = qk.shape  # 更新B和N
            # 打印v.shape
            #print("v.shape:", v.shape)

        # 拆分Q/K并计算注意力
        q, k = qk.chunk(2, dim=-1)  # 各(B*area, N, C)
        #q = q.view(-1, self.num_heads, self.head_dim)
        #k = k.view(-1, self.num_heads, self.head_dim)
        #v = v.view(-1, self.num_heads, self.head_dim)

        # FlashAttention或标准注意力
        if x.is_cuda and USE_FLASH_ATTN:
            q = q.view(B, N, self.num_heads, self.head_dim)
            k = k.view(B, N, self.num_heads, self.head_dim)
            v = v.view(B, N, self.num_heads, self.head_dim)
            x = flash_attn_func(
                q.contiguous().half(),
                k.contiguous().half(),
                v.contiguous().half()
            ).to(q.dtype)
        else:
            q = q.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)
            k = k.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)
            v = v.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)

            attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
            max_attn = attn.max(dim=-1, keepdim=True).values
            exp_attn = torch.exp(attn - max_attn)
            attn = exp_attn / exp_attn.sum(dim=-1, keepdim=True)
            x = (v @ attn.transpose(-2, -1))

            x = x.permute(0, 3, 1, 2)
        
        
        # 重组网格划分
        if area > 1:
            x = x.view(B//area, h_split, w_split, H//h_split, W//w_split, -1)
            x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # 恢复原始布局
            x = x.view(B//area, H, W, -1).permute(0, 3, 1, 2)  # (B, C, H, W)
        else:
            x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        #print("x.shape:", x.shape)
        return self.proj(x + pp)  # 残差连接与投影

    def process_offset(self, x, x1, offset_h, offset_w, grid_h, grid_w):
        """处理单个偏移网格"""
        B, C, H, W = x.shape
        #print("x.shape:", x.shape)
        # 计算有效区域
        start_h = offset_h
        end_h = H - (H - offset_h) % grid_h
        start_w = offset_w
        end_w = W - (W - offset_w) % grid_w
        #print("start_h:", start_h, "end_h:", end_h, "start_w:", start_w, "end_w:", end_w)
        
        # 截取有效区域
        valid_x = x[:, :, start_h:end_h, start_w:end_w]
        new_h_split = (end_h - start_h) // grid_h
        new_w_split = (end_w - start_w) // grid_w
        processed = self.process_input(valid_x, new_h_split, new_w_split, new_h_split * new_w_split)
        
        # 重建完整特征图
        output = x1.clone()
        output[:, :, start_h:end_h, start_w:end_w] = processed
        return output

    def forward(self, x):
        identity = x.clone()
        B, C, H, W = x.shape
        offsets, (grid_h, grid_w) = self.get_offset_grids(H, W)
        #print('x.shape:', x.shape)
        # 生成四种偏移网格
        # offsets表示四种偏移量,注意右或下或右和下的超出图片边界的格子要去掉
        # 故4种网格划分，左上角起始点为(0,0),(0,grid_w//2),(grid_h//2,0),(grid_h//2,grid_w//2)
        # 右下角终止点为(H - 1, W - 1), (H - 1, W - grid_w//2 - 1), (H - grid_h//2 - 1, W - 1), (H - grid_h//2 - 1, W - grid_w//2 - 1)
        # 对后3种网格划分，被格子覆盖的部分计算注意力，未被覆盖的部分使用第一种网格划分对应位置的原值填充，这样4种结果算出来大小都是一样的
        # 最后将4种结果加权融合,根据self.fusion_weights进行加权
        h_split, w_split = self.get_splits(self.area) if self.area > 1 else (1, 1)
        x1 = self.process_input(x, h_split, w_split, self.area)

        results = []
        results.append(x1)
        for offset in offsets:
            res = self.process_offset(x, x1, offset[0], offset[1], grid_h, grid_w)
            results.append(res)
        
        # 加权融合
        weights = torch.softmax(self.fusion_weights, dim=0)  # 使用softmax确保权重和为1
        weights = weights.view(1, 4, 1, 1, 1)
        fused = (torch.stack(results, dim=1) * weights).sum(dim=1)
        #print("fused.shape:", fused.shape)
        #return fused
        #残差连接
        return fused + identity