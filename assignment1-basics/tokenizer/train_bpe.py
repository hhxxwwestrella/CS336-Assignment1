from tokenizer.pretokenization_example import find_chunk_boundaries
from collections import defaultdict
from tqdm import tqdm

import os
import time
import regex as re
import multiprocessing as mp

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def regex_pre_tokenize(text, table_to_update, pat=PAT):
    tokens_in_text = re.findall(pat, text)
    for token in tokens_in_text:
        table_to_update[tuple(token.encode('utf-8'))] += 1

def process_chunk(args: tuple[str, int, int, list[str], bool]):
    filename, start, end, special_tokens, show_tqdm = args
    chunk_table = defaultdict(int)

    with open(filename, 'rb') as f:
        f.seek(start)
        data = f.read(end - start).decode('utf-8', errors='ignore')

    pattern = "|".join(map(re.escape, special_tokens))
    parts = re.split(f"({pattern})", data)

    if show_tqdm:
        for part in tqdm(parts, desc=f"pre-tokenizing in one chunk"):
            if not part:
                continue
            elif part in special_tokens:
                chunk_table[(part.encode("utf-8"),)] += 1
            else:
                regex_pre_tokenize(part, table_to_update=chunk_table)
    else:
        for part in parts:
            if not part:
                continue
            elif part in special_tokens:
                chunk_table[(part.encode("utf-8"),)] += 1
            else:
                regex_pre_tokenize(part, table_to_update=chunk_table)

    return chunk_table

def parallel_process(filename: str, boundaries: list[int], num_workers: int, special_tokens: list[str]):
    tasks = [(filename, s_e[0], s_e[1], special_tokens, idx==0) for idx, s_e in enumerate(zip(boundaries[:-1], boundaries[1:]))]

    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(process_chunk, tasks)

    if len(results) == 1: # not parallel
        token_freq_table = results[0]
    else:
        token_freq_table = defaultdict(int)
        for result in results:
            for k, v in result.items():
                token_freq_table[k] += v

    return token_freq_table

def get_pair_freq_and_index(token_freq_table: dict[int], special_tokens: list[str]):
    pair_freq_table = defaultdict(int)
    pair_in_tokens = defaultdict(set)
    for token, freq in token_freq_table.items():
        for i in range(len(token)-1):
            pair = (token[i], token[i+1])
            pair_freq_table[pair] += freq
            pair_in_tokens[pair].add(token)
    return pair_freq_table, pair_in_tokens

def merge(token_freq_table: dict[int], vocab: dict[int, bytes], num_rounds: int, special_tokens: list[str]):
    def update_frequencies():
        # update pair_freq_table and pair_in_tokens
        affected_tokens = pair_in_tokens[pair_to_merge].copy()
        for affected_token in affected_tokens:
            affected_token_freq = token_freq_table[affected_token]

            for i in range(len(affected_token)-1):
                affected_pair = (affected_token[i], affected_token[i+1])
                pair_freq_table[affected_pair] -= affected_token_freq
                pair_in_tokens[affected_pair].discard(affected_token)
                if pair_freq_table[affected_pair] <= 0:
                    del pair_freq_table[affected_pair]
                    del pair_in_tokens[affected_pair]

            new_token_key = []
            i = 0
            while i < len(affected_token):
                if i+1 < len(affected_token) and (affected_token[i], affected_token[i+1]) == pair_to_merge:
                    new_token_key.append(new_pair_index)
                    i += 2
                else:
                    new_token_key.append(affected_token[i])
                    i += 1
            new_token_key = tuple(new_token_key)

            # replace the token in token freq table:
            del token_freq_table[affected_token]
            token_freq_table[new_token_key] = affected_token_freq

            # new pair counts
            for i in range(len(new_token_key)-1):
                new_pair = (new_token_key[i], new_token_key[i+1])
                pair_freq_table[new_pair] += affected_token_freq
                pair_in_tokens[new_pair].add(new_token_key)

    merges_in_order = []
    pair_freq_table, pair_in_tokens = get_pair_freq_and_index(token_freq_table, special_tokens) # initialization

    for _ in tqdm(range(num_rounds), desc="Merging"):
        pair_to_merge = max(pair_freq_table.items(), key=lambda x: (x[1], vocab[x[0][0]], vocab[x[0][1]]))[0]
        new_pair_index = len(vocab)
        pair_to_merge_in_char = (vocab[pair_to_merge[0]], vocab[pair_to_merge[1]])

        vocab[new_pair_index] = b''.join(pair_to_merge_in_char)
        merges_in_order.append(pair_to_merge_in_char)
        update_frequencies()

    assert len(vocab) == 256 + len(special_tokens) + num_rounds
    # print(f"updated vocab length: {len(vocab)} = 256 initial bytes + f"{len(special_tokens) } special tokens + {num_rounds} merges")
    # print(f"merges in order: \n{merges_in_order}")
    return merges_in_order

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], num_chunks: int):
    """
    :param input_path: Path to a text file with BPE tokenizer training data
    :param vocab_size: A positive integer that defines the maximum final vocabulary size (including the initial byte vocabulary, vocabulary items produced from merging, and any special tokens)
    :param special_tokens: A list of strings to add to the vocabulary. These special tokens do not otherwise affect BPE training.
    :param num_chunks: A positive integer representing how many chunks we split the text for parallel processing.

    :return vocab: dict[int, bytes] The tokenizer vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes)
    :return merges: list[tuple[bytes, bytes]] A list of BPE merges produced from training. Each list item is a tuple of bytes (<token1>, <token2>), representing that <token1> was merged with <token2>. The merges should be ordered by order of creation.
    """
    # Initialize vocab dict
    vocab = {}
    for i in range(0, 256):
        vocab[len(vocab)] = bytes([i])
    for special_token in special_tokens:
        current_vocab_size = len(vocab)
        vocab[current_vocab_size] = special_token.encode("utf-8")

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

    time_start = time.time()
    token_freq_table = parallel_process(input_path, boundaries, num_workers=num_chunks, special_tokens=special_tokens)
    time_end = time.time()
    print(f"pre-tokenization took {time_end - time_start:.2f} seconds")


    num_rounds = vocab_size - len(vocab)
    merges_in_order = merge(token_freq_table, vocab, num_rounds, special_tokens)

    return vocab, merges_in_order

if __name__ == '__main__':
    train_bpe("/Users/hanxingwen/Desktop/cs336/Asgn1/assignment1-basics/tests/fixtures/corpus.en", 270, special_tokens=["<|endoftext|>"], num_chunks=1)
