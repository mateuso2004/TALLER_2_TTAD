"""Actividad C - Multiplicación de 100 matrices aleatorias con numpy.dot y tqdm.

Ejecución:
    uv run python actividad_c.py

Resultado:
    Multiplicando matrices: 100%|████████████████████| 4950/4950 [00:04<00:00, 1090.39it/s]
    Matrices generadas: 100 de tamaño 500x500
    Multiplicaciones realizadas (np.dot): 4950
    Shape de cada resultado: (500, 500)
    Response time: 4.6002 seconds   
"""

import time

import numpy as np
from tqdm import tqdm


def main() -> None:
    num_matrices = 100
    matrix_size = 500  

    np.random.seed(56) #fijamos semilla

    start = time.time()

    # Generamos las 100 matrices
    matrices = [np.random.rand(matrix_size, matrix_size) for _ in range(num_matrices)]
    total_ops = num_matrices * (num_matrices - 1) // 2
    resultados = []

    with tqdm(total=total_ops, desc="Multiplicando matrices") as pbar:
        for i in range(num_matrices):
            for j in range(i + 1, num_matrices):
                producto = np.dot(matrices[i], matrices[j])
                resultados.append(producto)
                pbar.update(1)

    elapsed = time.time() - start

    print(f"\nMatrices generadas: {num_matrices} de tamañ   o {matrix_size}x{matrix_size}")
    print(f"Multiplicaciones realizadas (np.dot): {len(resultados)}")
    print(f"Shape de cada resultado: {resultados[0].shape}")
    print(f"Response time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()
