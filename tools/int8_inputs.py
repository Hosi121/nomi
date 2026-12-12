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


def pattern_bytes(pattern, size, width):
    if width not in (1, 2) or size <= 0 or size % width:
        raise ValueError("invalid input size")
    if pattern == "fixed":
        block = b"".join((i * 37 % 65).to_bytes(width, "little") for i in range(65))
        return (block * (size // len(block) + 1))[:size]
    if pattern == "edges" and width == 2:
        block = b"\0\x80" * 33 + b"\xff\x7f" * 33
        return (block * (size // len(block) + 1))[:size]
    return input_bytes({"random": 1, "edges": 2, "zeros": 3}[pattern], size)
