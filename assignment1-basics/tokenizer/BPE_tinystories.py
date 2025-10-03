from train_bpe import train_bpe
import pickle as pkl
import os
import time
import tracemalloc

tinystories_train_path = "/Users/hanxingwen/Desktop/cs336/Asgn1/data/TinyStoriesV2-GPT4-train.txt"

if __name__ == '__main__':
    tracemalloc.start()
    t0 = time.time()
    vocab, merges_in_order = train_bpe(tinystories_train_path, 10000, special_tokens=["<|endoftext|>"], num_chunks=4)
    t1 = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Training took {(t1 - t0):.2f} seconds ({(t1 - t0) / 3600:.2f} hours)")
    print(f"Peak memory usage: {peak / 1024**2:.2f} MB")


    if not os.path.exists("tinystories_vocab_and_merges.pkl"):
        with open("tinystories_vocab_and_merges.pkl", "wb") as f:
            pkl.dump((vocab, merges_in_order), f)

    # with open("tinystories_vocab_and_merges.pkl", "rb") as f:
    #     vocab, merges_in_order = pkl.load(f)
    #     # longest?
    #     print(sorted(vocab.values(), key=lambda x: len(x), reverse=True)[:50])
