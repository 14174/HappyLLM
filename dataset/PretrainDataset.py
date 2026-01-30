from torch.utils.data import Dataset

class PretrainDataset(Dataset):
    def __init__(self, data_path:str, tokenizer, max_seq_len=512):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.padding=0

        self._offsets=[]
        with open(data_path,'r') as f:
            self._offsets.append(0)
            while f.readline():
                self._offsets.append(f.tell())
        self._total_len=len(self._offsets)-1
        
    def __len__(self):
        return self._total_len
    def __getitem__(self, index:int):
        with open(self.data_path,'rb') as f:
            f.seek(self._offsets[index])
            line=f.readline().decode('utf-8')
        sample=json.loads(line)
        text=f"{self.tokenizer.bos_token}{sample['text']}"
        tokens=self.tokenizer(line)
        return tokens
