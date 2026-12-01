"""Actividad A - Procesamiento de imagen con NumPy.

Ejecución:
    uv run python actividad_a.py
Resultado:

    Formato: PNG, Tamaño: (1200, 801), Modo: RGB
    Shape: (801, 1200, 3), Dtype: uint8

    --- 1. Color RGB más frecuente ---
    Color RGB más frecuente: (70, 98, 59) (1195 píxeles)

    --- 2. Top 10 colores más frecuentes ---
    1. RGB(70, 98, 59) -> 1195 píxeles
    2. RGB(71, 96, 59) -> 1195 píxeles
    3. RGB(72, 96, 59) -> 1195 píxeles
    4. RGB(71, 97, 60) -> 1195 píxeles
    5. RGB(72, 98, 59) -> 1195 píxeles
    6. RGB(68, 97, 59) -> 1195 píxeles
    7. RGB(73, 97, 59) -> 1195 píxeles
    8. RGB(70, 97, 59) -> 1195 píxeles
    9. RGB(69, 96, 59) -> 1194 píxeles
    10. RGB(69, 97, 58) -> 1194 píxeles

    Píxeles reemplazados por azul RGB(0, 0, 255): 11948
    Imagen guardada en: data/cria-leopardo-nieves-top10-azul.png

    Response time: 0.5321 seconds
"""

import time

import numpy as np
from PIL import Image


def main() -> None:
    start = time.time()

    # Carga de la imagen y conversión a array de NumPy
    image = Image.open("data/cria-leopardo-nieves.png")
    print(f"Formato: {image.format}, Tamaño: {image.size}, Modo: {image.mode}")

    data = np.asarray(image)
    print(f"Shape: {data.shape}, Dtype: {data.dtype}")

    # 1. ¿Cuál es el color RGB más frecuente en la imagen?
    # Reestructuramos a (num_pixeles, 3) para contar cada tupla [R, G, B] con np.unique
    pixels = data.reshape(-1, 3)
    colors, frequency = np.unique(pixels, axis=0, return_counts=True)

    # Ordenamos los índices de mayor a menor frecuencia con np.argsort(...)[::-1]
    index_sorted = np.argsort(frequency)[::-1]

    most_frequent_color = colors[index_sorted[0]]
    most_frequent_count = frequency[index_sorted[0]]

    print("\n--- 1. Color RGB más frecuente ---")
    print(f"Color RGB más frecuente: {tuple(most_frequent_color.tolist())} ({most_frequent_count} píxeles)")

    # 2. Reemplaza los 10 colores más frecuentes (top 10) por azul RGB (0, 0, 255)
    top10_indices = index_sorted[:10]
    top10_colors = colors[top10_indices]
    top10_counts = frequency[top10_indices]

    print("\n--- 2. Top 10 colores más frecuentes ---")
    for rank, (color, count) in enumerate(zip(top10_colors, top10_counts), start=1):
        print(f"{rank:2d}. RGB{tuple(color.tolist())} -> {count} píxeles")

    data2 = data.copy()
    azul = np.array([0, 0, 255], dtype=np.uint8)

    # Máscara booleana vectorizada con np.logical_or para localizar todos los píxeles del top 10
    mask = np.zeros(data.shape[:2], dtype=bool)
    for color in top10_colors:
        mask = np.logical_or(mask, np.all(data == color, axis=-1))

    data2[mask] = azul

    output_path = "data/cria-leopardo-nieves-top10-azul.png"
    img_result = Image.fromarray(data2, "RGB")
    img_result.save(output_path)

    print(f"\nPíxeles reemplazados por azul RGB(0, 0, 255): {np.count_nonzero(mask)}")
    print(f"Imagen guardada en: {output_path}")

    # 3. Tiempo de ejecución usando la librería time
    elapsed = time.time() - start
    print(f"\nResponse time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()
