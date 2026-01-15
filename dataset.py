import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

from transformers import AutoTokenizer

class Dolma3Dataset(IterableDataset):
    def __init__(self, seq_len=1024, split="train", name="default", streaming=True, dataset_name="allenai/olmo-mix-1124", tokenizer_name="byte"):
        super().__init__()
        self.seq_len = seq_len
        self.dataset = load_dataset(dataset_name, name=name, split=split, streaming=streaming)
        self.tokenizer_name = tokenizer_name
        if tokenizer_name != "byte":
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def __iter__(self):
        # Create a buffer to hold tokens
        buffer = []
        for example in self.dataset:
            text = example['text']
            
            if self.tokenizer_name == "byte":
                # Simple byte-level encoding
                tokens = list(text.encode('utf-8'))
            else:
                # GPT-2 Tokenization
                tokens = self.tokenizer.encode(text)
                # Add EOS token if desired, but Dolma often has document boundaries
                tokens.append(self.tokenizer.eos_token_id)
                
            buffer.extend(tokens)
            
            # Yield chunks of seq_len + 1 (for input x and target y)
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len + 1:] # Non-overlapping for simplicity, or could slide
                
                # Convert to tensor
                data = torch.tensor(chunk, dtype=torch.long)
                x = data[:-1]
                y = data[1:]
                yield x, y

    @staticmethod
    def get_loader(batch_size, seq_len=1024, num_workers=0, split="train", tokenizer_name="byte"):
        if tokenizer_name == "custom":
             tokenizer_name = "./custom_tokenizer"
        ds = Dolma3Dataset(seq_len=seq_len, split=split, tokenizer_name=tokenizer_name)
        return DataLoader(ds, batch_size=batch_size, num_workers=num_workers)