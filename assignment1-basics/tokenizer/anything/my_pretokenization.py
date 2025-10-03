from ..pretokenization_example import find_chunk_boundaries
from collections import defaultdict
from tqdm import tqdm
import regex as re
import multiprocessing as mp

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
def regex_pre_tokenize(text, pat=PAT):
    pretok_freq_table = defaultdict(int)
    text_in_tokens = re.findall(pat, text)
    for token in text_in_tokens:
        pretok_freq_table[tuple(token.encode('utf-8'))] += 1
    return pretok_freq_table

def process_chunk(filename: str, start: int, end: int, special_tokens: list[str]):
    with open(filename, 'rb') as f:
        f.seek(start)
        data = f.read(end - start).decode('utf-8', errors='ignore')

    pattern = "|".join(map(re.escape, special_tokens))
    parts = re.split(f"({pattern})", data)

    chunk_freq_table = defaultdict(int)
    for part in tqdm(parts, total=len(parts), desc="Processing parts"):
        if not part or part in special_tokens:
            continue
        else:
            chunk_freq_table.update(regex_pre_tokenize(part))

    return chunk_freq_table

def parallel_process(filename: str, boundaries: list[int], num_workers: int):
    tasks = [(filename, s, e) for s, e in zip(boundaries[:-1], boundaries[1:])]

    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(process_chunk, tasks)
    merged_freq_table: dict[str, int] = {}
    for counts in results:
        for k, v in counts.items():
            merged_freq_table[k] = merged_freq_table.get(k, 0) + v
    return merged_freq_table



if __name__ == "__main__":
    special_tokens = ["<|endoftext|>"]
    FILENAME = "../../../data/TinyStoriesV2-GPT4-valid.txt"
    with open(FILENAME, "rb") as f:
        num_chunks = 4
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")
    print(boundaries)
    # final_counts = parallel_process("../../data/TinyStoriesV2-GPT4-train.txt", boundaries, num_workers=4)
    # print(final_counts)
    print(process_chunk(FILENAME, boundaries[0], boundaries[1], special_tokens))

