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

To be measured on two DGX Spark (GB10, 128 GB, Samsung MZALC4T0HBL1 4 TB PCIe 5.0 each) with DeepSeek-V4.1-Flash-1214.
