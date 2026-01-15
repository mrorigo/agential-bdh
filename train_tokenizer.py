import os
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from transformers import PreTrainedTokenizerFast

MAX_EXAMPLES = 500000

def train_tokenizer():
    print("Loading dataset...")
    # Load streaming dataset
    dataset = load_dataset("allenai/olmo-mix-1124", name="default", split="train", streaming=True)
 
    # Iterator for 200k samples
    def batch_iterator(batch_size=1000):
        batch = []
        count = 0
        for example in dataset:
            batch.append(example['text'])
            if len(batch) == batch_size:
                yield batch
                batch = []
            count += 1
            if count >= MAX_EXAMPLES:
                break
        if batch:
            yield batch

    print("Initializing tokenizer...")
    # Initialize BPE tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    # Trainer with 16k vocab
    trainer = trainers.BpeTrainer(
        vocab_size=16384, 
        special_tokens=["<|endoftext|>", "<|padding|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    
    print("Training tokenizer (this may take a while)...")
    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    
    # Save
    save_path = "custom_tokenizer"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        
    print(f"Saving to {save_path}...")
    tokenizer.save(os.path.join(save_path, "tokenizer.json"))
    
    # Wrap in Transformers for easy loading
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|padding|>"
    )
    fast_tokenizer.save_pretrained(save_path)
    print("Done!")

if __name__ == "__main__":
    train_tokenizer()
