"""Construct an encoder-only SD request, or a decoder request from a saved device cache."""
import argparse
import json
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    enc = commands.add_parser("encode", help="strip all prompts from an RGB request")
    enc.add_argument("rgb_request", type=Path)
    enc.add_argument("output", type=Path)
    dec = commands.add_parser("decode", help="ask new prompts using the embedding alone")
    dec.add_argument("embedding", type=Path)
    dec.add_argument("queries", help="JSON list of queries of [x,y,label] triples")
    dec.add_argument("output", type=Path)
    dec.add_argument("--interactive", action="store_true", help="finish each response before reading the next query")
    dec.add_argument("--reuse-bytes", type=int, default=0, help="extra RAM budget for interactive predictions")
    args = parser.parse_args()
    if args.mode == "encode":
        data = args.rgb_request.read_bytes()
        if data[:8] != b"ESAMRGB1":
            parser.error("expected an ESAMRGB1 image request")
        w, h, side, _ = struct.unpack_from("<4I", data, 8)
        if len(data) < 24 + 3 * w * h:
            parser.error("incomplete RGB data")
        args.output.write_bytes(b"ESAMENC1" + struct.pack("<4I", w, h, side, 0) + data[24:24 + 3 * w * h])
    else:
        if not 0 <= args.reuse_bytes <= 0xffffffff or (args.reuse_bytes and not args.interactive):
            parser.error("--reuse-bytes needs --interactive and an unsigned 32-bit byte count")
        data = args.embedding.read_bytes()
        if data[:8] not in (b"ESAMEMB1", b"ESAMEMS1"):
            parser.error("expected an EfficientSAM image cache from the encoder")
        w, h, side, _ = struct.unpack_from("<4I", data, 8)
        if len(data) != 24 + (side // 16) ** 2 * 256 * 4:
            parser.error("incorrect cache size")
        qs = json.loads(args.queries)
        if not qs or any(not 1 <= len(q) <= 6 for q in qs):
            parser.error("each request needs 1 to 6 points per query")
        payload = bytearray()
        for q in qs:
            payload.extend(struct.pack("<I", len(q)))
            for x, y, label in q:
                if not (0 <= x < w and 0 <= y < h and label in (0, 1, 2, 3)):
                    parser.error("invalid prompt coordinate or label")
                payload.extend(struct.pack("<ffi", x, y, label))
        header = (
            b"ESAMSEQ1" + struct.pack("<II", len(qs), args.reuse_bytes)
            if args.interactive else b"ESAMDEC1" + struct.pack("<I", len(qs))
        )
        args.output.write_bytes(header + data + payload)


if __name__ == "__main__":
    main()
