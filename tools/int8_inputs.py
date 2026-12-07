"""Deterministic inputs shared with the ESP-IDF parity harness."""


def input_bytes(pattern, size):
    if pattern == 0:
        return bytes(i * 37 % 65 for i in range(size))
    if pattern == 2:
        return bytes(127 if i // 33 % 2 else 128 for i in range(size))
    if pattern == 3:
        return bytes(size)
    state = 0x6d2b79f5
    out = bytearray(size)
    for i in range(size):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        out[i] = ((state >> 24) - 128) & 255
    return out
