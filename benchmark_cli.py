"""Run the browser benchmark against the bundled media from the command line."""
import argparse
from array import array
import asyncio
import json
from pathlib import Path
from struct import unpack_from
from sys import byteorder
import wave
from zlib import decompress

from public.neuroroute import benchmark

ASSETS = Path(__file__).with_name("public") / "assets"


def paeth(left, above, diagonal):
    estimate = left + above - diagonal
    return min((left, above, diagonal), key=lambda candidate: abs(estimate - candidate))


def image_fixture(path):
    # The bundled PNG is an 8-bit, non-interlaced RGB fixture.
    png = path.read_bytes()
    width, height = unpack_from(">II", png, 16)
    if png[24:29] != bytes((8, 2, 0, 0, 0)):
        raise ValueError("Expected an 8-bit RGB PNG fixture")
    blocks = []
    offset = 8
    while offset < len(png):
        size = unpack_from(">I", png, offset)[0]
        if png[offset + 4:offset + 8] == b"IDAT":
            blocks.append(png[offset + 8:offset + 8 + size])
        offset += size + 12
    packed = decompress(b"".join(blocks))
    stride = width * 3
    pixels = bytearray(stride * height)
    for y in range(height):
        start = y * (stride + 1)
        kind = packed[start]
        for x in range(stride):
            index = y * stride + x
            left = pixels[index - 3] if x >= 3 else 0
            above = pixels[index - stride] if y else 0
            diagonal = pixels[index - stride - 3] if y and x >= 3 else 0
            correction = (0, left, above, (left + above) >> 1, paeth(left, above, diagonal))[kind]
            pixels[index] = (packed[start + x + 1] + correction) & 255

    rgb = []
    for y in range(36):
        for x in range(36):
            index = int((y + 0.5) * height / 36) * stride + int((x + 0.5) * width / 36) * 3
            rgb.append(list(pixels[index:index + 3]))
    return {"type": "image", "width": width, "height": height, "rgb": rgb}


def audio_fixture(path):
    with wave.open(str(path), "rb") as clip:
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
            raise ValueError("Expected a mono 16-bit audio fixture")
        rate = clip.getframerate()
        samples = array("h", clip.readframes(clip.getnframes()))
    if byteorder == "big":
        samples.byteswap()
    return {
        "type": "audio", "sampleRate": rate, "duration": len(samples) / rate,
        "samples": [sample / 32768 for sample in samples],
    }


def fixtures():
    return {"image": image_fixture(ASSETS / "blue-sample.png"), "audio": audio_fixture(ASSETS / "tone-sample.wav")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    args = parser.parse_args()
    result = asyncio.run(benchmark(fixtures()))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for mode in ("adaptive", "fixed"):
        stats = result[mode]
        print(f"{mode.capitalize():8} {stats['passed']}/{stats['total']} passed · {stats['units']:.2f} mean CU · "
              f"{stats['p50']:.4f} ms p50 · {stats['p95']:.4f} ms p95 · {stats['calls']} API calls")
    print(f"Mean compute savings: {result['computeSaved']:.1f}%")
    for row in result["rows"]:
        for mode in ("adaptive", "fixed"):
            if not row[mode]["passed"]:
                print(f"Failed case [{mode}] {row['name']}: {row[mode]['answer']}")


if __name__ == "__main__":
    main()
