import torch
import torch.nn as nn

# 尝试相对导入（作为模块导入时），失败则使用绝对导入（直接运行时）
try:
    from .ModelConfig import ModelConfig
except ImportError:
    from ModelConfig import ModelConfig

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float=1e-6):
        super().__init__()
        # eps是为了防止除以0的情况
        self.eps = eps
        # weight是一个可学习的参数，全部初始化为1
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        # 计算RMSNorm的核心部分
        # x.pow(2).mean(-1, keepdim=True)计算了输入x的平方的均值
        # torch.rsqrt是平方根的倒数，这样就得到了RMSNorm的分母部分，再加上eps防止分母为0
        # 最后乘以x，得到RMSNorm的结果
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # forward函数是模型的前向传播
        # 首先将输入x转为float类型，然后进行RMSNorm，最后再转回原来的数据类型
        # 最后乘以weight，这是RMSNorm的一个可学习的缩放因子
        output = self._norm(x.float()).type_as(x)
        return output * self.weight




if __name__=="__main__":
    # 创建配置对象
    args = ModelConfig()
    
    # 创建RMSNorm层
    norm = RMSNorm(args.dim, args.norm_eps)
    
    # 创建测试数据
    x = torch.randn(1, 50, args.dim)
    
    # 前向传播
    output = norm(x)
    print(output.shape)
    
    # 输出: torch.Size([1, 50, 768])
