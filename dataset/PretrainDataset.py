from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_seq_len=512):
        """
        初始化预训练数据集（本地文件版本）
        
        Args:
            data_path (str): 数据集路径
            tokenizer: 分词器
            max_seq_len (int, optional): 最大序列长度. Defaults to 512.
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.padding = 0

        self._offsets = []
        with open(data_path, 'r') as f:
            self._offsets.append(0)
            while f.readline():
                self._offsets.append(f.tell())
        self._total_len = len(self._offsets) - 1
        
    def __len__(self):
        return self._total_len
    
    def __getitem__(self, index: int):
        with open(self.data_path, 'rb') as f:
            f.seek(self._offsets[index])
            line = f.readline().decode('utf-8')
        sample = json.loads(line)
        text = f"{self.tokenizer.bos_token}{sample['text']}"
        
        tokens = self.tokenizer(text).data['input_ids'][:self.max_seq_len]
        tokens_len = len(tokens)
        
        if tokens_len < self.max_seq_len:
            padding_len = self.max_seq_len - tokens_len
            tokens += ([self.padding] * padding_len)
        loss_mask = [1] * tokens_len + [0] * padding_len

        tokens = np.array(tokens)
        X = np.array(tokens[:-1]).astype(np.int64)
        Y = np.array(tokens[1:]).astype(np.int64)
        loss_mask = np.array(loss_mask).astype(np.int64)

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(loss_mask)


class ModelScopePretrainDataset(Dataset):
    def __init__(self, ms_dataset, tokenizer, max_seq_len=512, text_field='text'):
        """
        初始化 ModelScope 预训练数据集
        
        Args:
            ms_dataset: ModelScope 数据集对象
            tokenizer: 分词器
            max_seq_len (int, optional): 最大序列长度. Defaults to 512.
            text_field (str, optional): 文本字段名. Defaults to 'text'.
        """
        self.ms_dataset = ms_dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.text_field = text_field
        self.padding = 0
        
    def __len__(self):
        return len(self.ms_dataset)
    
    def __getitem__(self, index: int):
        sample = self.ms_dataset[index]
        
        if self.text_field not in sample:
            raise ValueError(f"样本缺少必需字段 '{self.text_field}'")
        
        text = sample[self.text_field]
        
        if not isinstance(text, str):
            raise ValueError(f"'{self.text_field}' 字段必须是字符串，当前类型为 {type(text)}")
        
        text = f"{self.tokenizer.bos_token}{text}"
        
        tokens = self.tokenizer(text).data['input_ids'][:self.max_seq_len]
        tokens_len = len(tokens)
        
        if tokens_len < self.max_seq_len:
            padding_len = self.max_seq_len - tokens_len
            tokens += ([self.padding] * padding_len)
        loss_mask = [1] * tokens_len + [0] * padding_len

        tokens = np.array(tokens)
        X = np.array(tokens[:-1]).astype(np.int64)
        Y = np.array(tokens[1:]).astype(np.int64)
        loss_mask = np.array(loss_mask).astype(np.int64)

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(loss_mask)
