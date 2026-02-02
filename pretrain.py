from typing import Any


from contextlib import nullcontext
import os
from logging import Logger

from torch import device
from HappyLLM.dataset import PretrainDataset
import Transformer
import ModelConfig
def get_lr(it, all):
    """
    计算当前迭代的学习率，使用余弦退火调度策略
    
    学习率调度策略：
    1. Warmup阶段：学习率从0线性增长到目标学习率
    2. 余弦退火阶段：学习率按余弦函数衰减到最小学习率
    3. 超出训练步数后：保持最小学习率
    
    Args:
        it (int): 当前迭代步数
        all (int): 总迭代步数
        
    Returns:
        float: 当前步数对应的学习率
    """
    warmup_iters = args.warmup_iters  # 预热迭代次数
    lr_decay_iters = all  # 学习率衰减的总迭代次数
    min_lr = args.learning_rate / 10  # 最小学习率，为初始学习率的1/10

    # Warmup阶段：线性增长
    if it < warmup_iters:
        return args.learning_rate * it / warmup_iters
    
    # 超出训练步数：保持最小学习率
    if it > lr_decay_iters:
        return min_lr
    
    # 余弦退火阶段
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 余弦系数
    return min_lr + coeff * (args.learning_rate - min_lr)

def train_epoch(epoch:int):
    """
    训练一个epoch
    Args:
        epoch (int): 当前epoch数
    1. 数据加载和设备转移
    2. 动态学习率调整
    3. 前向传播和损失计算
    4. 梯度累积和反向传播
    5. 梯度裁剪和优化器更新
    6. 日志记录和模型保存
    """
    start_time = time.time()
    Logger(f"开始训练第{epoch}个epoch")
    lr = get_lr(epoch*iter_per_epoch, args.epochs*iter_per_epoch)
    for step,(x,y,loss_mask) in enumerate(tqdm(train_loader)):
        x,y,loss_mask = x.to(device),y.to(device),loss_mask.to(device)

        for param_group in optimizer.param_groups:
            param_group['lr']=lr
        with ctx:
            out=model(x,y)
            #? 为什么要除以accumulation_steps？
            # 因为我们在每个迭代中计算了accumulation_steps次损失，所以要除以accumulation_steps来得到平均损失
            loss=out.last_loss/args.accumulation_steps
            loss_mask=loss_mask.view(-1)
            loss=torch.sum(loss*loss_mask)/loss_mask.sum()
        #scale有什么用？
        # 因为我们使用了混合精度训练，所以需要将损失缩放，以避免梯度下溢
        scaler.scale(loss).backward()

        # 梯度累积
        if (step+1) % args.accumulation_steps == 0:
            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            # 优化器更新
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        # 训练日志记录损失和学习率
        if step %args.log_interval == 0:
            print(f"Epoch: {epoch}, Step: {step}, Loss: {loss.item():.4f}, LR: {lr:.6f}, Time: {time.time()-start_time:.2f}")
            start_time = time.time()
            Logger(
              'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.7f} epoch_Time:{}min;'.format(
                    epoch + 1,
                    args.epochs,
                    step,
                    iter_per_epoch,
                    loss.item() * args.accumulation_steps,  # 恢复真实的loss值
                    optimizer.param_groups[-1]['lr'],
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60)  
            )
            if args.use_swanlab:
                swanlab.log({
                    "loss": loss.item() * args.accumulation_steps,
                    "lr": optimizer.param_groups[-1]['lr']
                })
            # 模型保存
        # 保存模型
        if (epoch+1) % args.save_interval == 0 and step == 0:
            model.eval()
            ckp=f'{args.save_dir}/pretrain_{lm_config.dim}_{lm_config.n_layer}_{lm_config.n_head}_{lm_config.vocab_size}.pth'
            state_dict=model.module.state_dict() if isinstance(model,torch.nn.DataParallel) else model.state_dict()
            torch.save(state_dict,ckp)
            model.train()

        if (step + 1) % 20000 == 0:
            model.eval()
            # 构建带步数的检查点文件名
            ckp = f'{args.save_dir}/pretrain_{lm_config.dim}_{lm_config.n_layers}_{lm_config.vocab_size}_step{step+1}.pth'

            # 保存模型状态字典
            state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            torch.save(state_dict, ckp)
            model.train()
    Logger(f"第{epoch}个epoch训练完成,耗时: {time.time()-start_time:.2f}s")
def init_model():
    """
    初始化模型和分词器
    
    功能包括：
    1. 加载预训练的分词器
    2. 创建Transformer模型
    3. 设置多GPU并行训练（如果可用）
    4. 将模型移动到指定设备
    5. 统计并打印模型参数量
    
    Returns:
        tuple: (model, tokenizer) 初始化后的模型和分词器
    """
    def count_parameters(model):
        """统计模型参数量"""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    model=Transformer(lm_config)

    num_gpus=torch.cuda.device_count()
    if num_gpus>1:
        Logger(f"使用{num_gpus}个GPU并行训练")
        model=torch.nn.DataParallel(model)
    model=model.to(args.device)
    Logger(f"模型参数量: {count_parameters(model):,}")
    return model,tokenizer
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description="预训练模型")
    # 路径参数
    parser.add_argument("--tokenizer_path",type=str,default="tokenizer.model",help="分词器路径")
    parser.add_argument("--data_path",type=str,default="train.json",help="训练数据路径")
    parser.add_argument("--save_dir",type=str,default="base_model_checkpoints",help="模型保存目录")
    # 模型配置参数

    parser.add_argument("--epochs",type=int,default=100,help="训练轮数")
    parser.add_argument("--batch_size",type=int,default=64,help="训练批次大小")
    parser.add_argument("--learning_rate",type=float,default=2e-4,help="学习率")
    parser.add_argument("--device",type=str,default="cuda:0" if torch.cuda.is_available() else "cpu",help="训练设备")
    parser.add_argument("--dtype",type=str,default="bfloat16" if torch.cuda.is_available() else "float32",help="数据类型")
    # 训练配置参数
    parser.add_argument("--use_swanlab",action="store_true",help="是否使用swanlab记录训练日志")
    parser.add_argument("--num_workers",type=int,default=4,help="数据加载线程数")
    # 训练优化参数
    parser.add_argument("--accumulation_steps",type=int,default=8,help="梯度累积步数")
    parser.add_argument("--clip_grad",type=float,default=1.0,help="梯度裁剪阈值")
    parser.add_argument("--warm_up_steps",type=int,default=0,help="学习率预热步数")
    # 训练日志参数
    parser.add_argument("--save_interval",type=int,default=100,help="模型保存间隔(epoch)")
    parser.add_argument("--log_interval",type=int,default=100,help="训练日志记录间隔(step)")
    parser.add_argument("--gpus",type=str,default="0,1,2,3,4,5,6,7",help="训练使用的GPU设备索引")
    args=parser.parse_args()

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"]=args.gpus

        if torch.cuda.is_available():
            args.device=f"cuda:{args.gpus.split(',')[0]}"
            Logger(f"使用GPU: {args.device}")
        else:
            Logger("未检测到GPU, 使用CPU训练")
            args.device="cpu"
    
    if args.use_swanlab:
        swanlab.init(
            project="HappyLLM",
            experiment_name=f"pretrain_{lm_config.dim}_{lm_config.n_layers}_{lm_config.vocab_size}",
            config=vars(args)
        )
    lm_config=ModelConfig(
        dim=1024,
        n_layers=18
    )
    max_seq_len=lm_config.max_seq_len
    os.makedirs(args.save_dir,exist_ok=True)

    torch.manual_seed(42)

    device_type= "cuda" if "cuda" in args.device else "cpu"
    ctx=nullcontext() if device_type=="cpu" else torch.amp.autocast()


    model,tokenizer=init_model()

    from modelscope.msdatasets import MsDataset
    train_ds =  MsDataset.load('ddzhu123/seq-monkey')

    train_ds=PretrainDataset(args.data_path,tokenizer,max_seq_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,  # 批次大小
        pin_memory=True,             # 将数据加载到固定内存中，加速GPU传输
        drop_last=False,             # 不丢弃最后一个不完整的批次
        shuffle=True,                # 随机打乱数据
        num_workers=args.num_workers # 数据加载的并行工作进程数
    )
    optimizer=optim.Adam(model.parameters(),lr=args.learning_rate)

    iter_per_opech=len(train_loader)
    Logger(f"每个epoch迭代次数: {iter_per_opech}")
    for epoch in range(args.epochs):
        train_epoch(epoch)