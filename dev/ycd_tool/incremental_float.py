"""RDR2 IncrementalFloat channel decoder (reference). See dev/rdr_ycd_helper/YcdRead.cs for the layout.

decode(channel_bytes, frames) -> per-frame floats; channel_bytes starts at the channel header
(NumInts, Counts, Quantum, Offset) and holds NumInts * 4 bytes.
"""
import struct
def decode(b, frames):
    numInts, counts, q, off = struct.unpack_from("<iiff", b, 0)
    c1, c2, c3 = counts & 0xFF, (counts >> 8) & 0xFF, (counts >> 16) & 0xFF
    data = int.from_bytes(b, "little")
    total = len(b) * 8
    def bits(pos, n):
        return (data >> pos) & ((1 << n) - 1) if n else 0
    pos = 128
    nc = (frames + 63) // 64
    offs = []
    for _ in range(nc): offs.append(bits(pos, c1)); pos += c1
    starts = []
    for _ in range(nc): starts.append(bits(pos, c2)); pos += c2
    widths = []
    for c in range(nc):
        steps = min(64, frames - c * 64) - 1
        w = []
        for _ in range((steps + 3) // 4):
            k = 0
            while pos < total and not (data >> pos) & 1: k += 1; pos += 1
            pos += 1; w.append(k)
        widths.append(w)
    base = pos + (32 - pos % 32) % 32
    def lane_bits(j, p, n):
        v = 0
        for i in range(n):
            t = p + i
            v |= ((data >> (base + ((t >> 5) * 4 + j) * 32 + (t & 31))) & 1) << i
        return v
    out = []
    for c in range(nc):
        steps = min(64, frames - c * 64) - 1
        lp = [offs[c]] * 4
        x = starts[c]; vel = 0; out.append(x)
        n = 0
        for k in widths[c]:
            for j in range(4):
                if n >= steps: break
                u = lane_bits(j, lp[j], k) if k else 0
                lp[j] += k
                vel += (u >> 1) ^ -(u & 1)
                x += vel; out.append(x); n += 1
    return [v * q + off for v in out[:frames]]
