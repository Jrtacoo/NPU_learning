"""CPU-only design checks for lessons 08-10. No CANN or third-party modules required."""
import unittest


def nz_offset(r, c, rows):
    # 16 位元素，C0 = 16。L1 中先按列组存放，再按原矩阵行存放。
    return (c // 16 * rows + r) * 16 + c % 16


def schedule(tiles, cube):
    # 每个动作表示该块已读完输入、完成输出并发出信号。
    first, second = ("S", "PV") if cube else ("P", "O")
    events = []
    for i in range(tiles + 1):
        if i < tiles:
            events.append((first, i))
        if i:
            events.append((second, i - 1))
    return events


class TestLayouts(unittest.TestCase):
    def test_cube_fractals(self):
        for m, n, k in [(64, 64, 64), (32, 64, 32), (64, 128, 32)]:
            # 对照 CubeTile::Reorder 的源分形起点、步长和块内转置。
            for i in range(m):
                for j in range(k):
                    a = ((i // 16 + j // 16 * (m // 16)) * 256
                         + i % 16 * 16 + j % 16)
                    self.assertEqual(a, nz_offset(i, j, m))
            for i in range(k):
                for j in range(n):
                    b = ((i // 16 + j // 16 * (k // 16)) * 256
                         + i % 16 * 16 + j % 16)
                    self.assertEqual(b, nz_offset(i, j, k))
                    # QK^T 特例：GM 中已经按 [N,K] 排列，L1 可连续复制到 L0B。
                    l0b = (i // 16 * n + j) * 16 + i % 16
                    self.assertEqual(l0b, nz_offset(j, i, n))

    def test_swizzle(self):
        for mt, nt in [(4, 6), (8, 6), (4, 3), (64, 64)]:
            expected = {(r, c) for r in range(mt) for c in range(nt)}
            for cores in (1, 20, 24):
                actual = []
                for core in range(cores):
                    for tile in range(core, mt * nt, cores):
                        actual.append((tile // (2 * nt) * 2 + tile % 2, tile // 2 % nt))
                self.assertEqual(set(actual), expected)
                self.assertEqual(len(actual), len(expected))

    def test_ping_pong(self):
        # 穷举两个 AIV 快慢不同的可达状态。每个元组是 AIC、AIV0、AIV1 各自的进度。
        for tiles in (1, 2, 3, 5, 16, 32):
            tracks = [schedule(tiles, cube) for cube in (True, False, False)]
            done = [[set(t[:i]) for i in range(len(t) + 1)] for t in tracks]
            todo, seen = [(0, 0, 0)], set()
            while todo:
                state = todo.pop()
                if state in seen:
                    continue
                seen.add(state)
                cube, v0, v1 = [done[j][pc] for j, pc in enumerate(state)]
                progress = False
                for lane, pc in enumerate(state):
                    if pc == len(tracks[lane]):
                        continue
                    op, i = tracks[lane][pc]
                    if op == "P" and ("S", i) not in cube:
                        continue
                    if op == "PV" and ("P", i) not in (v0 & v1):
                        continue
                    if op == "O" and ("PV", i) not in cube:
                        continue
                    if i >= 2:
                        # 旧槽还存在读者时不能覆盖。P 和 alpha 各由一个 AIV 写自己的半块。
                        if op == "S":
                            self.assertIn(("P", i - 2), v0 & v1)
                        if op == "P":
                            self.assertIn(("PV", i - 2), cube)
                            self.assertIn(("O", i - 2), (v0, v1)[lane - 1])
                        if op == "PV":
                            self.assertIn(("O", i - 2), v0 & v1)
                    new = list(state)
                    new[lane] += 1
                    todo.append(tuple(new))
                    progress = True
                if not progress:
                    self.assertEqual(state, tuple(map(len, tracks)), "pipeline stalled")

    def test_paged_offsets(self):
        lengths = [1, 15, 16, 17, 31, 48, 65, 129]
        width = (max(lengths) + 15) // 16
        pool = width * len(lengths) + 3
        table = [(i * 7 + 19) % pool for i in range(width * len(lengths))]
        self.assertEqual(len(set(table)), len(table))
        for hq, hkv in [(4, 4), (8, 2), (8, 1)]:
            for b, length in enumerate(lengths):
                for h in range(hq):
                    mapped = []
                    for start in range(0, length, 16):
                        page = table[b * width + start // 16]
                        off = (page * hkv + h // (hq // hkv)) * 16
                        mapped.extend(off + i for i in range(min(16, length - start)))
                    self.assertEqual(len(set(mapped)), length)
                    self.assertLess(max(mapped), pool * hkv * 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
