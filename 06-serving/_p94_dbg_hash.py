"""直接用 BlockAllocator 验证：不同内容的 prompt 会不会被 match_prefix 误命中。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blocks import BlockAllocator

bs = 16
a = BlockAllocator(1024, bs)

p0 = list(range(100000, 100128))
p1 = list(range(101320, 101448))

b0 = a.alloc(a.blocks_for(len(p0)))
a.commit_prefix(p0, b0)
hit, blocks = a.match_prefix(p1)
print("不同内容命中:", hit, blocks)

hit2, blocks2 = a.match_prefix(p0)
print("相同内容命中:", hit2, blocks2)

# 再看增量登记的写法
a2 = BlockAllocator(1024, bs)
b1 = a2.alloc(a2.blocks_for(len(p0)))
h, n = a2.commit_prefix_incremental(p0, b1, 0, 0)
print("增量登记 hash_state 是 _SEED?", h == 0x5EED_1A7E, "n_cached", n)
hit3, _ = a2.match_prefix(p1)
print("增量登记后不同内容命中:", hit3)
hit4, _ = a2.match_prefix(p0)
print("增量登记后相同内容命中:", hit4)
