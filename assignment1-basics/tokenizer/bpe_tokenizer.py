import pickle as pkl
from collections import defaultdict
import time
import regex as re
from collections.abc import Iterable, Iterator


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class BPETokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        """Construct a tokenizer from a given vocabulary, list of merges, and (optionally) a list of special tokens."""
        v_k_dict= {}
        for k, v in vocab.items():

            v_k_dict[v] = k

        self.vocab = vocab
        self.chars_to_int = v_k_dict
        self.merges = merges
        self.special_tokens = special_tokens


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        """
        Class method that constructs and return a Tokenizer from a serialized vocabulary and list of merges (in the same format that your BPE training code output) and (optionally) a list of special tokens.
        """
        with open(vocab_filepath, 'rb') as f:
            vocab = pkl.load(f)

        with open(merges_filepath, 'rb') as f:
            merges = pkl.load(f)

        if special_tokens:
            special_tokens = special_tokens

        return cls(vocab, merges, special_tokens)

    def encode(self, text: str, pat: str = PAT) -> list[int]:
        """Encode an input text into a sequence of token IDs"""
        start_time = time.time()
        # step 1: pre-tokenize
        if self.special_tokens:
            pattern = "|".join(map(re.escape, sorted(self.special_tokens, key=len, reverse=True)))
            parts = re.split(f"({pattern})", text)
        else: # no special tokens
            parts = [text]

        parts = [part for part in parts if part] # filter out empty parts


        pre_tokens = {}
        tokens_in_order = {}

        order = 0
        for part in parts:
            if self.special_tokens and part in self.special_tokens:
                tokens_in_order[order] = self.chars_to_int[part.encode("utf-8")]
                order += 1
            else:
                tokens_in_part = re.findall(pat, part)
                for token in tokens_in_part:
                    tokens_in_order[order] = token
                    order += 1
                    lst = []
                    for char in token:
                        # print(len(char.encode("utf-8")))
                        # print(char.encode("utf-8"))
                        char_encoded = char.encode('utf-8')
                        encoded_len = len(char_encoded)
                        if encoded_len == 1:
                            lst.append(self.chars_to_int[char_encoded])
                        else: # longer
                            # print(char_encoded)
                            for i in range(encoded_len):
                                # print(bytes([char_encoded[i]]))
                                lst.append(self.chars_to_int[bytes([char_encoded[i]])])
                        pre_tokens[token] = tuple(lst)

        # step 2: apply merges
        for token in pre_tokens:
            current_tuple = pre_tokens[token]

            while True:
                current_possible_pairs = list(zip(current_tuple[:-1], current_tuple[1:]))
                merge_candidates = []
                for pair in current_possible_pairs:
                    pair_in_chars = (self.vocab[pair[0]], self.vocab[pair[1]])
                    if pair_in_chars in self.merges:
                        merge_candidates.append(pair_in_chars)

                if not merge_candidates:
                    break

                merge_order = []
                for candidate in merge_candidates:
                    pair_in_indices = (self.chars_to_int[candidate[0]], self.chars_to_int[candidate[1]])
                    merged_char = b''.join(candidate)
                    merge_idx = self.chars_to_int[merged_char]
                    merge_order.append((pair_in_indices, merge_idx))

                selected_merge = min(merge_order, key=lambda x: x[1])

                i = 0
                updated_tuple = []
                while i < len(current_tuple):
                    if i == len(current_tuple)-1:
                        updated_tuple.append(current_tuple[i])
                        break
                    else:
                        if (current_tuple[i], current_tuple[i+1]) == selected_merge[0] :
                            updated_tuple.append(selected_merge[-1])
                            i += 2
                        else:
                            updated_tuple.append(current_tuple[i])
                            i += 1
                updated_tuple = tuple(updated_tuple)
                pre_tokens[token] = updated_tuple
                current_tuple = updated_tuple

                if len(updated_tuple) == 1:
                    break

        # step 3: get the list
        encoded_tokens = []

        for order, token in tokens_in_order.items():
            if type(token) == int: # special token already converted
                encoded_tokens.append(token)
            else:
                for char_idx in pre_tokens[token]:
                    encoded_tokens.append(char_idx)

        end_time = time.time()

        num_tokens = len(tokens_in_order)
        num_encoded_bytes = len(encoded_tokens)
        encoding_time = end_time - start_time

        print(f"Encoding {num_tokens} tokens in {num_encoded_bytes} bytes took {encoding_time:.2f} seconds")
        print(f"Compression ratio (bytes/token): {num_encoded_bytes/num_tokens}; throughput (bytes/second): {num_encoded_bytes/encoding_time}")
        print()
        return encoded_tokens

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is required for memory-efficient tokenization of large files that we cannot directly load into memory."""
        for token in iterable:
            yield from self.encode(token)

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of token IDs into text"""
        decoded_string = b""

        for id_in_vocab in ids:
            try:
                char = self.vocab[id_in_vocab]
                decoded_string += char
            except KeyError:
                print(f"{id_in_vocab} is an invalid id! Use the replacement character instead.")
                decoded_string += b"\xef\xbf\xbd".decode("utf-8")

        decoded_string = decoded_string.decode("utf-8", errors="replace")

        return decoded_string


if __name__ == "__main__":
    with open("tinystories_vocab_and_merges.pkl", "rb") as f:
        vocab, merges = pkl.load(f)

    VOCAB_PATH = "/Users/hanxingwen/Desktop/cs336/Asgn1/assignment1-basics/tests/fixtures/gpt2_vocab.json"
    MERGES_PATH = "/Users/hanxingwen/Desktop/cs336/Asgn1/assignment1-basics/tests/fixtures/gpt2_merges.txt"


    # vocab = {} # int: bytes
    # with open(VOCAB_PATH, 'r') as f:
    #     loaded = json.load(f)
    #     for k, v in loaded.items():
    #         vocab[v] = k.encode('utf-8')
    #
    # single_256 = [bytes([i]) for i in range(256)]
    # for single in single_256:
    #     if single not in vocab.values():
    #         vocab[len(vocab)] = single
    #
    # merges = []
    # with open(MERGES_PATH, 'r') as f:
    #     for line in f:
    #         pairs = tuple(line.split())
    #         merges.append(pairs)



    # print(tok1.chars_to_int)

    from tests.test_tokenizer import get_tokenizer_from_vocab_merges_path
    tok2 = get_tokenizer_from_vocab_merges_path(VOCAB_PATH, MERGES_PATH, special_tokens=["<|endoftext|>", "<|endoftext|><|endoftext|>"])
    text = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>"

    text = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>"
    print(tok2.encode(text))

    print(tok2.decode(tok2.encode(text)))
    # print(tok1.encode(text))






