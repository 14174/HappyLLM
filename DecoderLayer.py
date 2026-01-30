import torch
import torch.nn as nn
from ModelConfig import ModelConfig
import torch.nn.functional as F
from Attention import Attention
from MLP import MLP
from RMSNorm import RMSNorm
from RoPE import precompute_freqs_cis
class DecoderLayer(nn.Module):
    def __init__(self,args:ModelConfig,layer_id:int):
        super().__init__()
        self.dim=args.dim
        self.n_heads=args.n_heads

        self.head_dim=self.dim//self.n_heads

        self.attention=Attention(args)
        self.ffn=MLP(args.dim,args.hidden_dim,args.multiple_of,args.dropout)
        self.layer_id=layer_id

        self.attention_norm=RMSNorm(args.dim,args.norm_eps)
        self.ffn_norm=RMSNorm(args.dim,args.norm_eps)
    
    def forward(self,x,freqs_cos:torch.Tensor,freqs_sin:torch.Tensor):
        # pre norm + RoPE + attention
        attn_output=self.attention(self.attention_norm(x),freqs_cos,freqs_sin)
        # residual connection
        x=x+attn_output
        # pre norm + FFN
        ffn_output=self.ffn(self.ffn_norm(x))
        # residual connection
        x=x+ffn_output
        return x
if __name__=='__main__':
    # 创建LLaMADecoderLayer实例
    args=ModelConfig()
    decoderlayer = DecoderLayer(args,0)

    # 模拟输入数据
    dim = args.dim
    seq_len = 50

    x = torch.randn(1, seq_len, dim) # [bs, seq_len, dim]

    freqs_cos, freqs_sin = precompute_freqs_cis(dim//args.n_heads, seq_len)

    out = decoderlayer(x, freqs_cos, freqs_sin)

    print(out.shape) # 形状和输入的x一样 [batch_size, seq_len, dim]

