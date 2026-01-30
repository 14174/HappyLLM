import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput, CausalLMOutputWithPast
from ModelConfig import ModelConfig
from DecoderLayer import DecoderLayer
from RMSNorm import RMSNorm
from typing import Optional
import torch.nn.functional as F
from RoPE import precompute_freqs_cis
class Transformer(PreTrainedModel):
    config_class = ModelConfig
    last_loss=Optional[torch.Tensor]

    def __init__(self,args:ModelConfig):
        super().__init__(args)
        self.args=args
        self.vocab_size=args.vocab_size
        self.n_layers=args.n_layers
        # 词嵌入层
        self.token_embedding=nn.Embedding(self.vocab_size,args.dim)
        
        self.dropout=nn.Dropout(args.dropout)
        self.layers=nn.ModuleList([DecoderLayer(args,layer_id) for layer_id in range(self.n_layers) ])
 
        self.norm=RMSNorm(args.dim,eps=args.norm_eps)
        # 输出层 向量转换为词汇表大小的向量
        self.output=nn.Linear(args.dim,self.vocab_size,bias=False)

        self.token_embedding.weight=self.output.weight

        # 预计算旋转位置编码
        freqs_cos,freqs_sin=precompute_freqs_cis(args.dim//self.args.n_heads,args.max_seq_len)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # 初始化权重
        self.apply(self._init_weights)
        for pn,p in self.named_parameters():
            if pn.endswith('output.weight'):
                torch.nn.init.normal_(p,mean=0.0,std=0.02)

        self.last_loss=None
        # HF格式输出结果
        self.OUT=CausalLMOutputWithPast()
        # 定义不拆分的模块
        self._no_split_modules=[name for name,_ in self.named_modules()]
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0):
        """
        logits: [B, V]
        返回过滤后的 logits（被过滤的 token 置为 -inf）
        """
        B, V = logits.shape

        # --- Top-K: 只保留概率最大的 K 个 token ---
        if top_k and top_k > 0 and top_k < V:
            kth_vals = torch.topk(logits, top_k, dim=-1).values[:, -1]  # [B] 第K大值
            logits = logits.masked_fill(logits < kth_vals.unsqueeze(-1), float("-inf"))

        # --- Top-P: nucleus sampling，保留累计概率 <= P 的最小集合 ---
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)     # [B, V]
            sorted_probs = F.softmax(sorted_logits, dim=-1)                             # [B, V]
            cumprobs = torch.cumsum(sorted_probs, dim=-1)                               # [B, V]

            # 标记需要移除的 token：累计概率超过 top_p 的都移除（保留至少一个）
            to_remove = cumprobs > top_p
            to_remove[:, 0] = False

            # 把要移除的位置设为 -inf，再映射回原顺序
            sorted_logits = sorted_logits.masked_fill(to_remove, float("-inf"))
            logits = torch.gather(sorted_logits, dim=-1, index=torch.argsort(sorted_idx, dim=-1))

        return logits

    def forward(self,tokens:torch.Tensor,targets:Optional[torch.Tensor]=None,**kwargs)->torch.Tensor:
        """
        tokens: [batch_size, seq_len]
        targets: [batch_size, seq_len]
        """
        if 'input_ids' in kwargs:
            tokens = kwargs['input_ids']
        if 'targets' in kwargs:
            targets = kwargs['targets']
        
        
        _bsz,seqlen=tokens.shape

        h=self.token_embedding(tokens)

        h=self.dropout(h)
        freqs_cos=self.freqs_cos[:seqlen]
        freqs_sin=self.freqs_sin[:seqlen]

        for layer in self.layers:
            h=layer(h,freqs_cos,freqs_sin)
        h=self.norm(h)

        if targets is not None:
            logits=self.output(h)
            # 计算损失
            self.last_loss=F.cross_entropy(logits.view(-1,self.vocab_size),targets.view(-1),ignore_index=0,reduction='none')
        else:
            logits=self.output(h[:,[-1],:])
            self.last_loss=None
        
        self.OUT.__setitem__('logits',logits)
        self.OUT.__setitem__('last_loss',self.last_loss)
        return self.OUT
    
    @torch.inference_mode()
    def generate(self,idx,stop_id=None,max_new_tokens=256,temperature=1.0,top_k=None,top_p=None):
        """
        idx: [batch_size, seq_len]
        stop_id: 停止生成的token id,比如<|endoftext|>
        max_new_tokens: 最大生成token数，窗口最大长度
        temperature: 温度参数
        top_k: 只保留top_k个token
        top_p: 只保留top_p概率累加的token
        """
        # 检查输入是否为2D张量
        if idx.dim() != 2:
            raise ValueError("idx must be a 2D tensor")
        gen_idx=idx.shape[1]
        

        for _ in range(max_new_tokens):
            # 截取窗口内的token,输入模型的是窗口内的token
            idx_window=idx if gen_idx<=self.args.max_seq_len else idx[:,-self.args.max_seq_len:]
            # 每次预测一个token
            logits=self.forward(idx_window).logits[:,-1,:]
            if temperature is not None and temperature>0:
                logits=logits/temperature

            # 过滤logits
            logits=self.top_k_top_p_filtering(logits,top_k,top_p)
            probs=F.softmax(logits,dim=-1)
            idx_next=torch.multinomial(probs,num_samples=1)

            idx=torch.cat((idx,idx_next),dim=1)
            
            if stop_id is not None and stop_id in idx_next:
                break

        return idx[:,gen_idx:]

if __name__=='__main__':
   # LLaMA2Model.forward 接受两个参数，tokens和targets，其中tokens是输入的张量, 应为int类型
    x = torch.randint(0, 6144, (1, 50)) # [bs, seq_len]
    # 实例化LLaMA2Model
    args=ModelConfig()
    model = Transformer(args=args)
    # 计算model的全部参数
    num_params = sum(p.numel() for p in model.parameters())
    print('Number of parameters:', num_params)

    out = model(x)
    print(out.logits.shape) # [batch_size, 1, vocab_size]





