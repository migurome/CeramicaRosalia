"""Recorta las obras: quita el fondo, ajusta al contorno y aplica un tono tierra cálido.
Uso: python procesar_obras.py   (lee los .jpg de esta carpeta, escribe en obras/)"""
import glob, os
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
from scipy import ndimage
from rembg import remove, new_session

SALIDA = "obras"
NOMBRES = {  # nombre de archivo -> nombre de la obra en la web
    "20200321_161535.jpg": "cantaro",
    "20210209_175012.jpg": "venus",
    "Busto Confusion.jpg": "confusion",
    "IMG-20221124-WA0000.jpg": "torso",
    "Separador.jpg": "separador",
}
SIN_NARANJA = {"20200321_161535.jpg"}  # la tabla de barro bajo el cántaro no es parte de la obra

def limpiar_mascara(alfa, im, sin_naranja):
    a = np.array(alfa)
    if sin_naranja:
        hsv = np.array(im.convert("HSV")).astype(int)
        a[(hsv[..., 1] > 70) & (hsv[..., 0] < 30)] = 0  # tono naranja saturado
    etiquetas, n = ndimage.label(a > 30)
    if n > 1:  # quedarse solo con la pieza más grande (quita motas sueltas)
        tam = ndimage.sum(np.ones_like(a), etiquetas, range(1, n + 1))
        a[etiquetas != (np.argmax(tam) + 1)] = 0
    return Image.fromarray(a)

def tono_tierra(rgb):
    # Calienta la imagen: mezcla suave con un viraje sepia y algo más de contraste.
    gris = ImageOps.grayscale(rgb)
    sepia = ImageOps.colorize(gris, black="#2e120c", white="#f7e6dc", mid="#b0553d")
    out = Image.blend(rgb, sepia, 0.32)
    return ImageEnhance.Contrast(out).enhance(1.08)

os.makedirs(SALIDA, exist_ok=True)
sesion = new_session("isnet-general-use")
for f in sorted(glob.glob("*.jpg")):
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    im.thumbnail((1600, 1600))
    recorte = remove(im, session=sesion, post_process_mask=True)
    alfa = limpiar_mascara(recorte.getchannel("A"), im, f in SIN_NARANJA).filter(ImageFilter.GaussianBlur(0.8))  # borde menos dentado
    caja = alfa.point(lambda a: 255 if a > 30 else 0).getbbox()
    assert caja, f"No se detectó la obra en {f}"
    color = tono_tierra(im)
    color.putalpha(alfa)
    obra = color.crop(caja)
    pad = int(max(obra.size) * 0.04)
    lienzo = Image.new("RGBA", (obra.width + 2 * pad, obra.height + 2 * pad), (0, 0, 0, 0))
    lienzo.paste(obra, (pad, pad))
    lienzo.thumbnail((1100, 1100))
    destino = os.path.join(SALIDA, NOMBRES.get(f, os.path.splitext(f)[0]) + ".webp")
    lienzo.save(destino, quality=88)
    print(f, "->", destino, lienzo.size)
