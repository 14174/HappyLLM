from csv import Dialect
import torch
import torch.nn as nn
from RoPE import apply_rotary_emb,precompute_freqs_cis
from ModelConfig import ModelConfig
from Utils import repeat_kv
import torch.nn.functional as F
import math
class Attention(nn.Module):
    def __init__(self,args:ModelConfig):
        super().__init__()
        self.args = args
        self.n_kv_heads=args.n_heads if args.n_kv_heads is None else args.n_kv_heads

        assert args.n_heads%self.n_kv_heads==0
        self.n_heads=args.n_heads

        # 模型并行大小，默认1
        model_parallel_size=1 
        self.n_local_heads=args.n_heads//model_parallel_size
        self.n_local_kv_heads=self.n_kv_heads//model_parallel_size

        self.n_rep=self.n_local_heads//self.n_local_kv_heads
        self.head_dim=args.dim//args.n_heads 
        
        self.wq=nn.Linear(args.dim,self.n_heads*self.head_dim,bias=False)
        self.wk=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)
        self.wv=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)

        self.wo=nn.Linear(self.n_heads*self.head_dim,args.dim,bias=False)

        self.dropout=args.dropout
        self.attention_dropout = nn.Dropout(self.dropout)
        self.resid_dropout = nn.Dropout(self.dropout)

        mask=torch.full((1,1,args.max_seq_len,args.max_seq_len),float('-inf'))
        mask=torch.triu(mask,diagonal=1)

        self.register_buffer('mask',mask)

    def forward(self,x:torch.Tensor,freqs_cos:torch.Tensor,freqs_sin:torch.Tensor):
        bsz,seqlen,_=x.shape
        # 计算 QKV
        xq=self.wq(x)
        xk=self.wk(x)
        xv=self.wv(x)
        # print(f'xq.shape,xk.shape,xv.shape={xq.shape,xk.shape,xv.shape}')
        xq=xq.view(bsz,seqlen,self.n_heads,self.head_dim)
        xk=xk.view(bsz,seqlen,self.n_kv_heads,self.head_dim)
        xv=xv.view(bsz,seqlen,self.n_kv_heads,self.head_dim)
        # print(f'xq.shape,xk.shape,xv.shape={xq.shape,xk.shape,xv.shape}')

        # 应用 RoPE 旋转位置编码
        xq,xk=apply_rotary_emb(xq,xk,freqs_cos,freqs_sin)
        # GQA 重复K/V头数次
        xk=repeat_kv(xk,self.n_rep)
        xv=repeat_kv(xv,self.n_rep)
        # btsz, n_heads, seqlen, head_dim
        xq=xq.transpose(1,2)
        xk=xk.transpose(1,2)
        xv=xv.transpose(1,2)
        # 计算得分
        scores=torch.matmul(xq,xk.transpose(2,3))/math.sqrt(self.head_dim)
        scores+=self.mask[:,:,:seqlen,:seqlen]

        scores=F.softmax(scores.float(),dim=-1).type_as(xq)
        scores=self.attention_dropout(scores)
        output=torch.matmul(scores,xv)
        # 拼接多头结果，再投影到 dim 维度
        output=output.transpose(1,2).contiguous().view(bsz,seqlen,self.n_heads*self.head_dim)
        output=self.wo(output)
        output=self.resid_dropout(output)
        return output

if __name__=="__main__":
    # 创建配置对象
    
    # 创建Attention层
    args = ModelConfig()
    attention_model = Attention(args)
    
    # 创建测试数据
    batch_size = 1
    seq_len = 50  # 假设实际使用的序列长度为50
    dim = args.dim
    x = torch.rand(batch_size, seq_len, dim)  # 随机生成输入张量
    
    # 模拟 RoPE 频率
    freqs_cos, freqs_sin = precompute_freqs_cis(args.dim//args.n_heads, seq_len)
    
    # 前向传播
    output = attention_model(x, freqs_cos, freqs_sin)
    
    # 输出: torch.Size([1, 50, 768])
    print("Output shape:", output.shape)



