"""Standard-library PNG reader and writer."""

from __future__ import annotations

import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from semantimill.png_io import decode_png, encode_png, read_png, write_png


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


class PngTests(unittest.TestCase):
    def test_rgb_round_trip(self) -> None:
        image = [[(x * 40, y * 60, (x + y) * 20) for x in range(5)] for y in range(3)]
        width, height, channels, data = decode_png(encode_png(image))
        self.assertEqual((width, height, channels), (5, 3, 3))
        expected = bytes(value for row in image for pixel in row for value in pixel)
        self.assertEqual(data, expected)

    def test_greyscale_round_trip_through_a_file(self) -> None:
        image = [[(x * 17 + y * 3) % 256 for x in range(7)] for y in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grey.png"
            write_png(path, image)
            width, height, channels, data = read_png(path)
        self.assertEqual((width, height, channels), (7, 4, 1))
        self.assertEqual(data, bytes(value for row in image for value in row))

    def test_all_row_filters_decode(self) -> None:
        width, channels = 3, 3
        rows = [bytes([10, 20, 30, 40, 50, 60, 70, 80, 90]), bytes([15, 25, 35, 45, 55, 65, 75, 85, 95])]
        previous = bytearray(width * channels)
        expected = b"".join(rows)
        for kind in range(5):
            with self.subTest(filter=kind):
                raw = bytearray()
                prior = previous
                for row in rows:
                    encoded = bytearray(len(row))
                    for i, value in enumerate(row):
                        left = row[i - channels] if i >= channels else 0
                        up = prior[i]
                        upper_left = prior[i - channels] if i >= channels else 0
                        if kind == 0:
                            predictor = 0
                        elif kind == 1:
                            predictor = left
                        elif kind == 2:
                            predictor = up
                        elif kind == 3:
                            predictor = (left + up) >> 1
                        else:
                            p = left + up - upper_left
                            pa, pb, pc = abs(p - left), abs(p - up), abs(p - upper_left)
                            predictor = left if pa <= pb and pa <= pc else (up if pb <= pc else upper_left)
                        encoded[i] = (value - predictor) & 0xFF
                    raw += bytes([kind]) + encoded
                    prior = bytearray(row)
                payload = (
                    b"\x89PNG\r\n\x1a\n"
                    + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, len(rows), 8, 2, 0, 0, 0))
                    + _chunk(b"IDAT", zlib.compress(bytes(raw)))
                    + _chunk(b"IEND", b"")
                )
                self.assertEqual(decode_png(payload)[3], expected)

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_png(b"not a png")
        with self.assertRaises(ValueError):
            encode_png([[(0, 0, 0), (0, 0)]])
        with self.assertRaises(ValueError):
            encode_png([[300]])
        with self.assertRaises(ValueError):
            encode_png([])


if __name__ == "__main__":
    unittest.main()
