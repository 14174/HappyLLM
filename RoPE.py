import torch
def precompute_freqs_cis(dim:int,max_seq_len:int,theta:float=1e4):
    # [dim//2]
    freqs=1.0/(theta**(torch.arange(0,dim,2).float()/dim))
    # [max_seq_len]
    t=torch.arange(max_seq_len,dtype=freqs.dtype,device=freqs.device)
    # [max_seq_len,dim//2]
    theta=torch.outer(t,freqs).float()
    cos=torch.cos(theta)
    sin=torch.sin(theta)

    return cos,sin  
def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    # 获取x的维度数
    # x.shape=[btsz,len,n_head,dim],ndim=4
    ndim = x.ndim
    
    # 断言，确保1在x的维度范围内
    assert 1 < ndim
    
    # 断言，确保freqs_cis的形状与x的第二维和最后一维相同
    # freq.shape=[len,dim//2]
    assert freqs_cis.shape == (x.shape[1], x.shape[-1]), f"Shape mismatch: freqs_cis.shape={freqs_cis.shape}, expected (x.shape[1], x.shape[-1])=({x.shape[1]}, {x.shape[-1]})"
    
    # 构造一个新的形状，除了第二维和最后一维，其他维度都为1，这样做是为了能够将freqs_cis与x进行广播操作
    # shape=[1,len,1,dim]
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    
    # 将freqs_cis调整为新的形状，并返回
    return freqs_cis.view(shape)

def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    # 将查询和键张量转换为浮点数，并重塑形状以分离实部和虚部
    # 每个Q 拆成 2个[btsz,len,n_head,dim//2],实部对应token点对的第一个点组成的向量
    xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
    xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)

    # 重新塑形频率张量以进行广播
    freqs_cos = reshape_for_broadcast(freqs_cos, xq_r)
    freqs_sin = reshape_for_broadcast(freqs_sin, xq_r)

    # 应用旋转，分别计算旋转后的实部和虚部
    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
    xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos

    # 将最后两个维度合并，并还原为原始张量的形状
    xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
    xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)


if __name__=='__main__':
    xq = torch.randn(1, 50, 6, 48) # bs, seq_len, dim//n_head, n_head_dim
    xk = torch.randn(1, 50, 6, 48) # bs, seq_len, dim//n_head, n_head_dim

    # 使用 precompute_freqs_cis 函数获取 sin和cos
    cos, sin = precompute_freqs_cis(48, 50)
    print(cos.shape, sin.shape)
    xq_out, xk_out = apply_rotary_emb(xq, xk, cos, sin)

    print(xq_out.shape, xk_out.shape)

