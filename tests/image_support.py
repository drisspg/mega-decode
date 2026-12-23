"""Synthetic images for the vision tests, the same bytes on every machine."""

import base64
import io

from PIL import Image, ImageDraw, ImageFont

# Name -> (height, width): one token, thin strips, a phone photo's shape and a 4K screen.
SIZES = {
    "dot": (1, 1),
    "tiny": (20, 33),
    "strip": (40, 1200),
    "tower": (900, 30),
    "square": (448, 448),
    "portrait": (1200, 700),
    "screen": (2160, 3840),
}


def gradient(height: int, width: int) -> Image.Image:
    """Smooth colors under circles and diagonal lines, without any text."""
    red = Image.linear_gradient("L").resize((width, height))
    green = Image.linear_gradient("L").rotate(90).resize((width, height))
    blue = Image.radial_gradient("L").resize((width, height))
    image = Image.merge("RGB", (red, green, blue))
    draw = ImageDraw.Draw(image)
    for i in range(6):
        x, y, r = width * (i + 1) // 7, height * (i % 3 + 1) // 4, min(height, width) // 9
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(40 * i, 255 - 40 * i, 90))
        draw.line((0, y, width, height - y), fill=(255, 255, 40 * i), width=1 + r // 6)
    return image


def screenshot(total: str = "$1,284.50", *, size: tuple[int, int] = (1440, 900)) -> Image.Image:
    """An order page whose total is ``total``."""
    width = size[0]
    image = Image.new("RGB", size, (245, 246, 248))
    draw = ImageDraw.Draw(image)

    def text(x: int, y: int, value: str, points: int, fill: str = "black") -> None:
        draw.text((x, y), value, fill=fill, font=ImageFont.load_default(points))

    draw.rectangle((0, 0, width, 64), fill=(32, 60, 120))
    text(24, 16, "Northwind Orders", 28, "white")
    rows = [("Item", "Status"), ("Desk lamp", "Shipped"), ("Notebook", "Delayed")]
    for i, row in enumerate(rows):
        for x, value in zip((60, 860), row, strict=True):
            text(x, 120 + 60 * i, value, 26)
    draw.rectangle((40, 420, width - 40, 520), fill="white", outline=(32, 60, 120), width=3)
    text(60, 450, "Order total", 32)
    text(860, 450, total, 32, "darkred")
    draw.rounded_rectangle((60, 600, 300, 670), 12, fill=(20, 140, 70))
    text(105, 615, "Check out", 30, "white")
    return image


def encoded(image: Image.Image, fmt: str = "PNG", **options) -> bytes:
    data = io.BytesIO()
    image.save(data, fmt, **options)
    return data.getvalue()


def data_url(image: Image.Image | bytes, fmt: str = "PNG") -> str:
    data = image if isinstance(image, bytes) else encoded(image, fmt)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(data).decode()}"


def image_part(image: Image.Image | bytes, fmt: str = "PNG") -> dict:
    return {"type": "image_url", "image_url": {"url": data_url(image, fmt)}}
