import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

tokenizer = tiktoken.get_encoding("gpt2")


# 3. Dataloaders with PyTorch
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenizes the entire text
        token_ids = tokenizer.encode(txt)

        # Uses a sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    # Returns the total number of rows in the dataset
    def len(self):
        return len(self.input_ids)

    # Returns a single row from the datase
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    # Initializes the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Creates dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # drop_last=True drops the last batch if it is shorter than the
    # specified batch_size to prevent loss spikes during training.
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        # The number of CPU processes to use for preprocessing
        num_workers=num_workers,
    )

    return dataloader


# 2. Tokenization with BPE

# tokenizer = tiktoken.get_encoding("gpt2")

# Tokenization + conversion into token IDs as a single step
# enc_text = tokenizer.encode(raw_text)
# enc_sample = enc_text[50:]

# The context size determines how many tokens are included in the input.
# context_size = 4
# x = enc_sample[:context_size]
# y = enc_sample[1 : context_size + 1]

# Everything left of the arrow (---->) refers to the input an LLM would receive, and
# the token ID on the right side of the arrow represents the target token ID that the
# LLM is supposed to predict.
# for i in range(1, context_size + 1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#     print(context, "---->", desired)

# for i in range(1, context_size + 1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#     print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))

# 1. Manual tokenizer implementation

# preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
# preprocessed = [item.strip() for item in preprocessed if item.strip()]

# all_tokens = sorted(list(set(preprocessed)))
# all_tokens.extend(["<|endoftext|>", "<|unk|>"])

# vocab = {token: integer for integer, token in enumerate(all_tokens)}


# class SimpleTokenizerV1:
#     def __init__(self, vocab):
#         # Stores the vocabulary as a class attribute for access in the encode and decode methods
#         self.str_to_int = vocab
#         # Creates an inverse vocabulary that maps token IDs back to the original text tokens
#         self.int_to_str = {s: i for i, s in vocab.items()}

#     # Processes input text into token IDs
#     def encode(self, text):
#         preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
#         preprocessed = [item.strip() for item in preprocessed if item.strip()]
#         ids = [self.str_to_int[s] for s in preprocessed]
#         return ids

#     # Converts token IDs back into text
#     def decode(self, ids):
#         text = " ".join([self.int_to_str[i] for i in ids])
#         # Removes spaces before the specified punctuation
#         text = re.sub(r'\s+([,.?!"()\'])', r"\1", text)
#         return text

#     class SimpleTokenizerV2:
#         def __init__(self, vocab):
#             self.str_to_int = vocab
#             self.int_to_str = {i: s for s, i in vocab.items()}

#         def encode(self, text):
#             preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
#             preprocessed = [item.strip() for item in preprocessed if item.strip()]
#             # Replaces unknown words by <|unk|> tokens
#             preprocessed = [
#                 item if item in self.str_to_int else "<|unk|>" for item in preprocessed
#             ]
#             ids = [self.str_to_int[s] for s in preprocessed]
#             return ids

#         def decode(self, ids):
#             text = " ".join([self.int_to_str[i] for i in ids])
#             # Replaces spaces before the specified punctuations
#             text = re.sub(r'\s+([,.:;?!"()\'])', r"\1", text)
#             return text

#     tokenizer = SimpleTokenizerV2(vocab)
#     text1 = "Hello, do you like tea?"
#     text2 = "In the sunlit terraces of the palace."
#     text = " <|endoftext|> ".join((text1, text2))
#     print(tokenizer.encode(text))
#     print(tokenizer.decode(tokenizer.encode(text)))
