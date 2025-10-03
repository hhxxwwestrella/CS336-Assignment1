from tokenizer.pretokenization_example import (find_chunk_boundaries)
from collections import defaultdict, Counter
from tqdm import tqdm
import regex as re
import multiprocessing as mp

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def regex_pre_tokenize(text, table_to_update, pat=PAT):
    text_in_tokens = re.findall(pat, text)
    for token in text_in_tokens:
        table_to_update[tuple(token.encode('utf-8'))] += 1

def tuple_subset(tuple_A, tuple_B):
    candidates = []
    for i in range(len(tuple_B)-1):
        candidates.append((tuple_B[i], tuple_B[i+1]))

    matched_indices = [(i, i+1) for i in range(len(candidates)-1) if tuple_A == candidates[i]]

    return matched_indices

def update_pretok_freq_table(pair_to_merge, pair_to_merge_id, pretok_freq_table):
    updated_table = defaultdict(int)

    for tok_tuple, count in pretok_freq_table.items():
        i = 0
        new_tuple = []
        while i < len(tok_tuple):
            if i < len(tok_tuple) - 1 and (tok_tuple[i], tok_tuple[i+1]) == pair_to_merge:
                new_tuple.append(pair_to_merge_id)
                i += 2
            else:
                new_tuple.append(tok_tuple[i])
                i += 1
        updated_table[tuple(new_tuple)] += count

    return updated_table

def merge(pretok_freq_table, vocab, num_rounds, num_special_tokens):
    pair_to_merge = ()
    merges_in_order = []

    for round_i in range(num_rounds):
        if pair_to_merge:
            pretok_freq_table = update_pretok_freq_table(
                pair_to_merge, pair_to_merge_id, pretok_freq_table
            )

        current_freq_table = defaultdict(int)
        for tok_tuple, count in pretok_freq_table.items():
            for idx in range(len(tok_tuple) - 1):
                left, right = tok_tuple[idx], tok_tuple[idx+1]
                current_freq_table[(left, right)] += count

        max_count_tuple = max(current_freq_table.items(), key=lambda x: (x[1], (vocab[x[0][0]], vocab[x[0][1]])))

        pair_to_merge = max_count_tuple[0]

        pair_to_merge_id = len(vocab)
        pair_to_merge_in_chars = (vocab[pair_to_merge[0]] + vocab[pair_to_merge[1]])

        vocab[pair_to_merge_id] = pair_to_merge_in_chars
        merges_in_order.append((vocab[pair_to_merge[0]], vocab[pair_to_merge[1]]))
    assert len(vocab) == 256 + num_special_tokens + num_rounds
    print(f"updated vocab length: {len(vocab)} = 256 initial bytes + "
          f"{num_special_tokens} special tokens + {num_rounds} merges")
    print(f"merges in order: \n{merges_in_order}")
    return merges_in_order



def process_chunk(args: tuple[str, int, int, list[str]]):
    filename, start, end, special_tokens = args
    chunk_table = defaultdict(int)

    with open(filename, 'rb') as f:
        f.seek(start)
        data = f.read(end - start).decode('utf-8', errors='ignore')

    pattern = "|".join(map(re.escape, special_tokens))

    parts = re.split(f"({pattern})", data)

    for part in parts:
        if not part:
            continue
        elif part in special_tokens:
            chunk_table[(part.encode("utf-8"),)] += 1
        else:
            regex_pre_tokenize(part, table_to_update=chunk_table)

    return chunk_table


def parallel_process(filename: str, boundaries: list[int], num_workers: int, special_tokens: list[str]):
    tasks = [(filename, s, e, special_tokens) for s, e in zip(boundaries[:-1], boundaries[1:])]

    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(process_chunk, tasks)

    if len(results) == 1: # not parallel
        table_overall = results[0]
    else:
        table_overall = defaultdict(int)
        for result in results:
            for k, v in result.items():
                table_overall[k] += v

    return table_overall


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

    pretok_freq_table = parallel_process(input_path, boundaries, num_workers=num_chunks, special_tokens=special_tokens)


    num_rounds = vocab_size - len(vocab)
    merges_in_order = merge(pretok_freq_table, vocab, num_rounds, num_special_tokens=len(special_tokens))

    return vocab, merges_in_order

if __name__ == '__main__':
    vocab, merges_in_order = train_bpe("/Users/hanxingwen/Desktop/cs336/Asgn1/assignment1-basics/tests/fixtures/tinystories_sample_5M.txt", 270, special_tokens=["<|endoftext|>"], num_chunks=1)






