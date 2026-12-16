# 11. Remote reads: the worker reads part of the head's misses from its own drive

## What it is

With two machines (documents 2 to 4), an expert is in the head's cache, in the worker's, or in neither. One in neither is
a **miss**: the head reads it from its drive while the layer waits. A token still misses 2 to 5 experts on two machines,
and a short prompt's prefill reads about a third of the model from the head's one drive (document 9, constraint 1).

When the worker holds a full copy of the checkpoint on its own drive, the head can hand it part of each layer's misses:

1. At start the worker keeps `STBL_CLUSTER_READS=N` cache slots aside as **scratch** and says so at the handshake.
2. In each MoE layer, an expert that is in neither memory and whose fixed hash of (layer, expert) falls on the worker's
   side (`STBL_CLUSTER_READ_SHARE`, default 0.5) is sent to the worker with the layer's other remote pairs, at most N a
   call, instead of being read on the head.
3. The worker queues the experts it holds, then reads the handed-over ones from its drive into scratch slots while its GPU
   runs, then computes them. The scratch is a small LRU: an expert handed over again is not read again.
4. The rows come back in the same reply as before. The head's sum is unchanged, so the output stays the one-machine
   output: each pair is computed by the same kernels from the same bytes.

The two drives then read a layer's misses at the same time, and the head's drive reads half as many.

## Why the hash

A miss goes to the same machine every time, so the worker's scratch LRU caches the experts it is handed, and the head's
cache is not filled with them. The head's prefetches are unchanged: an expert it prefetched is in its cache when the
layer routes it, so it is not a miss and stays on the head.

## Setting it

- Worker: `STBL_CLUSTER_READS=N` (scratch slots; 0 or unset: off). Its `MODEL_DIR` must be a full copy, not a skeleton:
  `worker.py` refuses a checkpoint whose shard files have holes. `worker.py` leaves the N slots out of the experts it takes.
- Head: `STBL_CLUSTER_READ_SHARE=S` (0 to 1, default 0.5): the share of the hash space that is the worker's.
- `scripts/cluster/cluster.sh`: `WORKER_READS=N` and `READ_SHARE=S`.

An older worker answers the handshake without scratch slots, and the head then reads every miss itself, as before.

## Protocol change

The worker's `kClInfo` carries its capabilities in the sequence word: bit 0 the split prefill (as before), bits 8 and up
its scratch slots. A `kClReq` may now name experts the worker does not hold; with no scratch it still answers code 4, and
with more experts to read in one call than scratch slots it answers code 4 too.

## Statistics

At close the head prints `misses read by the worker A, read here B`; the worker prints, per head, the experts it read,
the time its host waited for them, and its scratch hits.

## Limits

- **Decode only.** The layer-wise prefill (`core/prefill_pass.cu`, and the split prefill of document 7) still reads every
  miss on the head.
- **DeepSeek-V4.1-Flash's expert layout only was run**, as for the rest of the cluster code.
- The worker's drive holds the whole checkpoint again (510 GB for DeepSeek-V4.1-Flash).

## Result

Two DGX Spark (GB10, 128 GB, Samsung MZALC4T0HBL1 4 TB PCIe 5.0 each, ConnectX-7 RoCE at 200 Gb/s), DeepSeek-V4.1-Flash-1214
(the full 510 GB checkpoint on both drives), 7 samples of the suite (`c-hashtable py-lru chat en-story zh-essay
bfcl-simple_python_0 bfcl-multiple_0`), `--tokens 1024`, `SUITE_CTX=262144`, page cache dropped on both machines before
the run, a fresh worker for every sample, by-id split unless the column says otherwise (document 4's rule without a key list; the worker takes about 4,400
experts). Decode tokens/s:

| Sample | One machine | Two, by id | Two, remote reads, 64 slots | Two, remote reads, 1,024 slots | Two, by usage, head warmed |
|---|---|---|---|---|---|
| c-hashtable | 29.39 | 39.42 | 33.03 | 39.58 | 41.09 |
| py-lru | 25.51 | 34.92 | 30.59 | 34.74 | 36.16 |
| en-story | 15.83 | 17.66 | 16.40 | 17.18 | 21.63 |
| zh-essay | 17.31 | 19.89 | 19.00 | 19.27 | 20.96 |
| chat | 19.19 | 22.65 | 21.67 | 21.97 | 25.34 |
| bfcl-simple_python_0 | 24.67 | 30.05 | 31.51 | 30.68 | 31.53 |
| bfcl-multiple_0 | 24.05 | 35.00 | 34.83 | 34.83 | 39.22 |
| **Mean** | **22.28** | **28.51** | **26.72** | **28.32** | **30.85** |

- Tokens identical to the one-machine run on all 7 samples in every column.
- **The usage split of document 4 is what pays here**: 30.85 tok/s, 38% over one machine and 8% over the by-id split,
  largest on long answers (en-story 17.66 to 21.63). The usage was recorded on one machine on 4 other samples of the suite
  (`bfcl-parallel_0 tau-airline-113 lbw-en-98 lbw-zh-95`, 1,240,290 expert uses, 14,517 of 15,360 experts used), so none of
  the 7 measured samples was seen. `split.py --worker 4412 --head 4940` (the slot counts the two engines report): the
  worker's 4,412 experts carry 43.7% of the uses, the head's cache can hold experts carrying 52.6%, and 3.7% fall on
  experts in neither. The head's cache was warmed with about 3,850 of its experts (`SUITE_WARM`, 1,100 slots left free).
- **Remote reads do not pay on this pair.** With 64 scratch slots the head's misses a token roughly halve (5.16 to 2.54)
  but decode is 6% slower: the handed-over experts never enter the head's cache, so the worker reads the same
  ones again and again (9,301 handed over on c-hashtable, where the head missed about 5,100 in all without them; 1,302
  scratch hits; 1.7 to 1.9 ms a read). With 1,024 slots the worker keeps what it reads, but those slots come out of its
  static share (about 3,400 experts in place of 4,400), and the result is a wash (28.32 against 28.51).
- So the feature stays off by default (`STBL_CLUSTER_READS` unset). It may still pay where the worker has memory to spare
  over its static share, or with a slower head drive; not measured.
