"""Checks `mnist read` on pictures. Needs ./mnist-train, filters.safetensors and MNIST in data/. Takes about 3 minutes.

    uv run --no-project --with pillow python tools/check_pictures.py

It enlarges 300 of MNIST's test digits, puts each somewhere on a bigger page, and saves that in four styles: dark on white
paper, light on a dark board, a rough imitation of a photo, with uneven light, a faint pen, blur, noise and JPEG, and that
photo with the digit tilted by up to 25 degrees.
"""
import glob, gzip, random, re, subprocess, tempfile

from PIL import Image, ImageFilter


def photo(page, rnd):
    size = page.size
    light = Image.linear_gradient("L").rotate(rnd.choice((0, 90, 180, 270))).resize(size).tobytes()
    noise = Image.effect_noise(size, 12).tobytes()
    ink = page.filter(ImageFilter.GaussianBlur(3)).tobytes()
    return Image.frombytes("L", size, bytes(max(0, min(255, int((190 + l * 40 / 255) * (1 - 0.65 * i / 255) + n - 128))) for i, l, n in zip(ink, light, noise)))


def main():
    pixels = gzip.open("data/t10k-images-idx3-ubyte.gz").read()[16:]
    labels = gzip.open("data/t10k-labels-idx1-ubyte.gz").read()[8:]
    rnd = random.Random(7)
    picks = rnd.sample(range(10000), 300)
    for style, end in (("paper", "png"), ("board", "png"), ("photo", "jpg"), ("tilted", "jpg")):
        with tempfile.TemporaryDirectory() as tmp:
            for i in picks:
                side = rnd.randint(150, 700)
                digit = Image.frombytes("L", (28, 28), pixels[i * 784 : (i + 1) * 784]).resize((side, side), Image.BICUBIC)
                if style == "tilted":
                    digit = digit.rotate(rnd.uniform(-25, 25), Image.BICUBIC, expand=True)
                    side = digit.width
                page = Image.new("L", (side + rnd.randint(50, 600), side + rnd.randint(50, 600)))
                page.paste(digit, (rnd.randint(0, page.width - side), rnd.randint(0, page.height - side)))
                out = {"paper": lambda: page.point(lambda v: 255 - v), "board": lambda: page.point(lambda v: 40 + v * 200 // 255), "photo": lambda: photo(page, rnd), "tilted": lambda: photo(page, rnd)}[style]()
                out.save(f"{tmp}/{i}_{labels[i]}.{end}")
            said = subprocess.run(["./mnist-train", "read", *sorted(glob.glob(f"{tmp}/*"))], check=True, capture_output=True, text=True).stdout
        answers = re.findall(r"_(\d)\.\w+: (\w)", said)
        assert len(answers) == len(picks)
        print(f"{style}: {sum(a == b for a, b in answers)} of {len(answers)} right", flush=True)


if __name__ == "__main__":
    main()
