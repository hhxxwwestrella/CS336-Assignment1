## Problem (`unicode1`): Understanding Unicode
(a) `chr(0)`: null character

(b) string representation: `'\x00'`; printed version: nothing

(c)
```bash
In [7]: "this is a test" + chr(0) + "string"
Out[7]: 'this is a test\x00string'

In [8]: print("this is a test" + chr(0) + "string")
this is a teststring
```

## Problem(`unicode2`): Unicode Encodings
(a) In utf-8, all the common characters in ASCII are encoded in 1 byte. In contrast, utf-16 and utf-32 use 2 and 4 bytes per character respectively, so the higher-order bytes of many low code point characters are null bytes (0x00), which is redundant.

(b) This function assumes a 1-1 mapping between bytes and characters, which is true for English but does not hold for Chinese (2 bytes per char).
```bash
---------------------------------------------------------------------------
UnicodeDecodeError                        Traceback (most recent call last)
Cell In[24], line 1
----> 1 decode_utf8_bytes_to_str_wrong("中文".encode("utf-8"))

Cell In[19], line 2, in decode_utf8_bytes_to_str_wrong(bytestring)
      1 def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
----> 2     return "".join([bytes([b]).decode("utf-8") for b in bytestring])

Cell In[19], line 2, in <listcomp>(.0)
      1 def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
----> 2     return "".join([bytes([b]).decode("utf-8") for b in bytestring])

UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4 in position 0: unexpected end of data
```

(c) `\xC0\xAF`
```python
print(bin(0xC0)) # 110xxxxx: indicating the start of a 2-byte sequence
print(bin(0xAF)) # 10xxxxxx: continuation byte
print(0b00000101111) # 47
print(hex(0b00000101111)) # 0x2f. This can be (and hence must be) encoded in 1 byte
```



## Problem (`train_bpe_tinystories`): BPE Training on TinyStories
### (a-1) How many hours and memory did training take?

```bash
pre-tokenizing in one chunk: 100%|██████████| 1359233/1359233 [01:14<00:00, 18217.80it/s]
pre-tokenization took 80.18 seconds # This is one of the four chunks!
# If not parallelized, it should take ~320 secs
Merging: 100%|██████████| 9743/9743 [01:41<00:00, 95.96it/s]
Training took 182.08 seconds (0.05 hours)
Peak memory usage: 50.91 MB
```

### (a-2) Longest token in the vocabulary?

' accomplishment'

### (b) What part of the tokenizer training process takes the most time?

pre-tokenization

## Problem(`train_bpe_expts_owt`): BPE Training on OpenWebText

Too heavy for my PC :(



## Problem (`tokenizer_experiments`): Experiments with tokenizers

### (a) Tokenizer's compression ratio

(Only use TinyStories are OWT is too heavy. For the same reason (b) is skipped)

Sampled ten docs and got this:

> Encoded 354 tokens in 354 bytes
> Encoded 667 tokens in 671 bytes
> Encoded 149 tokens in 150 bytes
> Encoded 166 tokens in 166 bytes
> Encoded 200 tokens in 200 bytes
> Encoded 130 tokens in 130 bytes
> Encoded 174 tokens in 175 bytes
> Encoded 211 tokens in 212 bytes
> Encoded 142 tokens in 142 bytes
> Encoded 132 tokens in 132 bytes
>
> The ratio of bytes/tokens is slightly higher than (but very close to) 1, meaning that most tokens are already in the vocabulary and do not need to be represented by subwords



### (c) Throughput of the tokenizer (bytes/second)

(the same ten samples)

> Encoding 354 tokens in 354 bytes took 0.04 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 9481.25576940269
>
> Encoding 667 tokens in 671 bytes took 0.12 seconds
> Compression ratio (bytes/token): 1.0059970014992503; throughput (bytes/second): 5819.4596610940525
>
> Encoding 149 tokens in 150 bytes took 0.03 seconds
> Compression ratio (bytes/token): 1.0067114093959733; throughput (bytes/second): 5717.114661141704
>
> Encoding 166 tokens in 166 bytes took 0.02 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 6655.970632659694
>
> Encoding 200 tokens in 200 bytes took 0.03 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 6768.882182540003
>
> Encoding 130 tokens in 130 bytes took 0.03 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 4878.18850369045
>
> Encoding 174 tokens in 175 bytes took 0.03 seconds
> Compression ratio (bytes/token): 1.0057471264367817; throughput (bytes/second): 5295.6473431694385
>
> Encoding 211 tokens in 212 bytes took 0.04 seconds
> Compression ratio (bytes/token): 1.004739336492891; throughput (bytes/second): 5281.902546525926
>
> Encoding 142 tokens in 142 bytes took 0.02 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 5972.874643988928
>
> Encoding 132 tokens in 132 bytes took 0.02 seconds
> Compression ratio (bytes/token): 1.0; throughput (bytes/second): 6920.774619365484

### (d) Why serializing the token IDs as a Numpy array of datatype `uint16`?

`uint16`  represents unsigned integers with 2-byte values ranging from 0 to 65535, which is enough for a vocabulary. In contrast, `int32` and `int64` can represent much more signed values, but we don't need that many (nor negative numbers) and each value would be saved in more bytes.



## Problem(`transformer_accounting`): Transformer LM resource accouting

### (a) Consider GPT-2 XL

> `vocab_size`: 50257
>
> `context_length`: 1024
>
> `num_layers`: 48
>
> `d_model`: 1600
>
> `num_heads`: 25
>
> `d_ff`: 6400

(1) How many trainable parameters?

```python
def accounting_trainable_params(vocab_size, context_length, num_layers, d_model, num_heads, d_ff):
    trainable_params = {}

    # token_embeddings: (vocab_size, d_model)
    trainable_params['token_embeddings'] = vocab_size * d_model

    # single transformer block: attn, ln1, ffn, ln2
    # attn: W_q, W_k, W_v, W_out, each d_model * d_model
    # ln1: d_model; ln2: d_model
    # ffn: W1, W2, W3, each d_model * d_ff
    # all these above, multiplied by num_layers
    trainable_params['transformer_attn'] = (4 * d_model * d_model) * num_layers
    trainable_params['transformer_ff'] = (4 * d_model * d_ff) * num_layers
    trainable_params['transformer_rmsnorm'] = (2 * d_model) * num_layers

    # ln_final: RMSNorm(d_model): d_model
    trainable_params['ln_final'] = d_model
    # lm_head: d_model * vocab_size
    trainable_params['lm_head'] = d_model * vocab_size

    total_trainable_params = 0
    for k, v in trainable_params.items():
        total_trainable_params += v

    return total_trainable_params
print(accounting_trainable_params(vocab_size=50257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=6400)) # 2,618,577,600
```

(2) Assuming each parameter is represented using single precision floating point, how much memory is required to just load this model?

* single precision floating point (FP32): 32 bit -> 4 bytes per param
* in GB: num_params * 4 / 1024 ** 3 -> ~ 9.755 GB



### (b & c) (GPT2-XL) Identify the matrix multiplies. How many FLOPS required in total?

(assuming the input sequence has `context_length` tokens)

>  token embeddings: lookup, not matmul
>
>  single layer: repeat `num_layer` times
>  - attn (Q, K, V, scaled_dot_product_attn, out)
>    self.q_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
>    self.k_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
>    self.v_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
>    scaled_dot_product_attn -> out:
>
>       - Queries * Keys.T: (d_model, d_model) @ (d_model, d_model) -> 2 * d_model ** 4
>       - attn_probs * Values: (d_model, d_model) @ (d_model, d_model) -> 2 * d_model ** 4
>    self.out_proj(out): (d_model, d_model) @ (d_model, tokens) -> 2 * tokens * d_model ** 3
>  - ffn
>  ```python
>    def forward(self, x: torch.Tensor) -> torch.Tensor:
>         """FFN(x) = SwiGLU(x, w1, w2, w3) = w2(SiLU(w1x) * w3x)"""
>         x_w1 = x @ self.w1.weight.T # (tokens, d_model) @ (d_model, d_ff) -> 2 * tokens * d_model ** 2 * d_ff
>         silu_x_w1 = x_w1 * torch.sigmoid(x_w1)
>
>         x_w3 = x @ self.w3.weight.T # (tokens, d_model) @ (d_model, d_ff) -> 2 * tokens * d_model ** 2 * d_ff
>        
>         return (silu_x_w1 * x_w3) @ self.w2.weight.T # (tokens, d_ff) @ (d_ff, d_model) -> 2 * tokens * d_ff ** 2 * d_model
> ```
>  lm_head: (tokens, d_model) @ (d_model, vocab_size) -> 2 * tokens * d_model ** 2 * vocab_size

Total FLOPs: 12,796,071,772,160,000

Part requiring the most FLOPs: ffn (9,663,676,416,000,000) 



### (d) Repeat analysis with GPT2- small, medium and large

* Small: 12 layers, 768 `d_model`, 12 heads
* Medium: 24 layers, 1024 `d_model`, 16 heads
* Large: 36 layers, 1280 `d_model`, 20 heads



NB: what is `d_ff`? I still use 6400

```bash
small: {'transformer_attn': 61229053771776, 'transformer_ffn': 958636700467200, 'lm_head': 60708423204864}
small in props: {'transformer_attn': 0.05666344342654646, 'transformer_ffn': 0.8871549223348183, 'lm_head': 0.056181634238635286}

medium: {'transformer_attn': 316659348799488, 'transformer_ffn': 2721291278745600, 'lm_head': 107926085697536}
medium in props: {'transformer_attn': 0.1006585374011972, 'transformer_ffn': 0.8650343057915385, 'lm_head': 0.03430715680726432}

large: {'transformer_attn': 1005022347264000, 'transformer_ffn': 5411658792960000, 'lm_head': 168634508902400}
large in props: {'transformer_attn': 0.15261566807315077, 'transformer_ffn': 0.8217766742400425, 'lm_head': 0.025607657686806683}

```

As the model size increases, the attention block takes up more proportions, and the other two take less.

Note that FFN is still the part requiring the most FLOPs



 ### (e) Take GPT2-XL and increase the context length to 16384

1. Total FLOPs in a forward pass

1024: 12,796,071,772,160,000

Now:185,862,780,354,560,000



2. Relative contribution of FLOPs

```python
{'transformer_attn': 0.22420192595682228, 'transformer_ffn': 0.7552064874335066, 'lm_head': 0.020591586609671083} # context_length = 1024

{'transformer_attn': 0.1454196204556933, 'transformer_ffn': 0.8318977170202788, 'lm_head': 0.022682662524027862} # context_length = 16384
```

## Problem (`learning_rate_tuning`)

Run the SGD example above with learning rate: 1, 1e1, 1e2, and 1e3, for just 10 training iterations.

```python
loss_1: [24.16925811767578, 23.212156295776367, 22.292953491210938, 21.410154342651367, 20.56231117248535, 19.748044967651367, 18.966022491455078, 18.214967727661133, 17.493654251098633, 16.800907135009766] # converges slower

loss_1e1: [24.16925811767578, 15.468326568603516, 9.899728775024414, 6.335826873779297, 4.054928779602051, 2.5951545238494873, 1.660899043083191, 1.062975287437439, 0.6803042888641357, 0.43539467453956604] # converges faster

loss_1e2: [24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578, 24.16925811767578] # stays the same

loss_1e3: [24.16925811767578, 8725.1015625, 3149762.0, 1137064064.0, 410480082944.0, 148183283924992.0, 5.349416556403098e+16, 1.931139342072283e+19, 6.971412345382756e+21, 2.516679782373781e+24] # diverges
```



## Problem(`adamwAccounting`):

Let's compute how much memory and compute running AdamW requires. Assume we are using float32 for every tensor.

