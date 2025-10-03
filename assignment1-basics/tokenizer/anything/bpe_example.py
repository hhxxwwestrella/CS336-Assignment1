from collections import defaultdict
from idlelib.sidebar import temp_enable_text_widget
from tqdm import tqdm
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
def regex_pre_tokenize(text, pat=PAT):
    pretok_freq_table = defaultdict(int)
    text_in_tokens = re.findall(pat, text)
    for token in text_in_tokens:
        pretok_freq_table[tuple(token.encode('utf-8'))] += 1
    return pretok_freq_table

def space_pre_tokenize(text):
    pretok_freq_table = defaultdict(int)
    text_in_tokens = text.split()
    for token in text_in_tokens:
        pretok_freq_table[tuple(token.encode('utf-8'))] += 1
    return pretok_freq_table


def tuple_subset(tuple_A, tuple_B):
    candidates = {}
    for i in range(len(tuple_B)-1):
        candidates[(tuple_B[i], tuple_B[i+1])] = (i, i+1)
    if tuple_A in candidates.keys():
        return candidates[tuple_A]
    else:
        return False

def merge(pretok_freq_table, num_rounds):
    def update_pretok_freq_table(pair_to_merge):
        # print(f"original: {pretok_freq_table.items()}")
        for tok_tuple, count in list(pretok_freq_table.items())[:]:
            merge_position = tuple_subset(pair_to_merge, tok_tuple)

            if merge_position:
                new_key = tuple([*list(tok_tuple[:merge_position[0]]), pair_to_merge_id, *list(tok_tuple[merge_position[1]+1:])])
                # print(f"old key: {tok_tuple}")
                pretok_freq_table[new_key] = count
                del pretok_freq_table[tok_tuple]
        # print(f"updated: {pretok_freq_table.items()}")
        return pretok_freq_table

    pair_to_merge = ()
    merges_in_order = []
    for round_i in tqdm(range(num_rounds), desc=f"Merging {num_rounds} rounds"):
        if pair_to_merge:
            pretok_freq_table = update_pretok_freq_table(pair_to_merge)

        current_freq_table = defaultdict(int)
        for tok_tuple, count in pretok_freq_table.items():
            for idx in range(len(tok_tuple)-1):
                current_freq_table[(tok_tuple[idx], tok_tuple[idx+1])] += count

        # print(current_freq_table)
        freq_sorted = sorted(current_freq_table.items(), key=lambda x: x[1], reverse=True)
        max_count = freq_sorted[0][1]
        most_frequent = [item for item in freq_sorted if item[1] == max_count]

        pair_to_merge = max(most_frequent)[0]
        pair_to_merge_id = len(vocab)
        pair_to_merge_in_chars = b"".join([vocab[pair_to_merge[0]], vocab[pair_to_merge[1]]])

        vocab[pair_to_merge_id] = pair_to_merge_in_chars
        merges_in_order.append(vocab[pair_to_merge[0]] + b'+' + vocab[pair_to_merge[1]])

    print(f"updated vocab length: {len(vocab)} = 257 + {num_rounds}")
    print(f"merges in order: {merges_in_order}")



if __name__ == "__main__":
    example_text = """low low low low low lower lower widest widest widest newest newest newest newest newest newest"""

    vocab = {i: bytes([i]) for i in range(256)}
    vocab["EoT"] = b"<|endoftext|>"
    pretok_freq_table = regex_pre_tokenize(example_text)
    # pretok_freq_table = space_pre_tokenize(example_text)
    print(pretok_freq_table)
    merge(pretok_freq_table, 12)