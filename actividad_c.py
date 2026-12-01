"""Actividad C - Multiplicación de 100 matrices aleatorias con numpy.dot y tqdm.

Ejecución:
    uv run python actividad_c.py

Resultado:
    Multiplicando matrices: 100%|████████████████████████████████████████████████████████████████████████████████████████████████| 4950/4950 [00:00<00:00, 75036.61it/s]
    Matrices generadas: 100 de tamaño 100x100
    Multiplicaciones realizadas (np.dot): 4950
    Shape de cada resultado: (100, 100)
    Response time: 0.0770 seconds
"""

import time

import numpy as np
from tqdm import tqdm


def main() -> None:
    num_matrices = 100
    matrix_size = 100  # Matrices cuadradas de 100x100

    np.random.seed(42) #fijamos semilla

    start = time.time()

    # Generamos 100 matrices aleatorias de tamaño (matrix_size, matrix_size)
    matrices = [np.random.rand(matrix_size, matrix_size) for _ in range(num_matrices)]

    # Total de pares (i, j) con i < j: 100 * 99 / 2 = 4950 multiplicaciones
    total_ops = num_matrices * (num_matrices - 1) // 2
    resultados = []

    with tqdm(total=total_ops, desc="Multiplicando matrices") as pbar:
        for i in range(num_matrices):
            for j in range(i + 1, num_matrices):
                producto = np.dot(matrices[i], matrices[j])
                resultados.append(producto)
                pbar.update(1)

    elapsed = time.time() - start

    print(f"\nMatrices generadas: {num_matrices} de tamaño {matrix_size}x{matrix_size}")
    print(f"Multiplicaciones realizadas (np.dot): {len(resultados)}")
    print(f"Shape de cada resultado: {resultados[0].shape}")
    print(f"Response time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()
