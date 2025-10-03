import pickle as pkl
import regex as re
import random
from tokenizer.bpe_tokenizer import BPETokenizer

if __name__ == '__main__':
    random.seed(42)

    special_tokens = ["<|endoftext|>"]
    # previously trained on tinystories
    with open("tinystories_vocab_and_merges.pkl", "rb") as f:
        vocab, merges = pkl.load(f)

    ts_tokenizer = BPETokenizer(vocab, merges, special_tokens=special_tokens)

    with open("../../data/TinyStoriesV2-GPT4-valid.txt") as f:
        data = f.read()
    pattern = "|".join(map(re.escape, special_tokens))
    parts = re.split(f"({pattern})", data)
    filtered_parts = [part for part in parts if part and part not in special_tokens]
    sampled_10 = random.sample(filtered_parts, 10)
    # print(*sampled_10, sep="\n")
    encoded_10 = []
    for sample in sampled_10:
        encoded_10.append(ts_tokenizer.encode(sample))

    # compression ratio: bytes/token
    # Encoded 354 tokens in 354 bytes
    # Encoded 667 tokens in 671 bytes
    # Encoded 149 tokens in 150 bytes
    # Encoded 166 tokens in 166 bytes
    # Encoded 200 tokens in 200 bytes
    # Encoded 130 tokens in 130 bytes
    # Encoded 174 tokens in 175 bytes
    # Encoded 211 tokens in 212 bytes
    # Encoded 142 tokens in 142 bytes
    # Encoded 132 tokens in 132 bytes




