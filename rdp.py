from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def run_rdp_pipeline(image_path: Path, output_path: Path | None = None) -> tuple[bool, int]:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Imagem não carregada")

    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    morphology_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilating_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed_image = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morphology_kernel)
    dilated_image = cv2.dilate(closed_image, dilating_kernel)

    contours, _ = cv2.findContours(
        dilated_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    img_rows, img_cols = img.shape
    image_area = float(img_rows * img_cols)
    minimum_area = image_area * 0.05
    maximum_area = float((img_cols - 20) * (img_rows - 20)) * 0.98
    epsilon_factor = 0.02

    valid_candidates: list[np.ndarray] = []
    rdp_approximations: list[np.ndarray] = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        area = abs(cv2.contourArea(contour))
        if perimeter < 100.0 or area < minimum_area or area >= maximum_area:
            continue

        valid_candidates.append(contour)
        rdp_approximations.append(
            cv2.approxPolyDP(contour, perimeter * epsilon_factor, True)
        )

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    stages: list[tuple[np.ndarray, str, str | None]] = [
        (img, "1. Imagem original", "gray"),
        (thresh, "2. Binarização de Otsu", "gray"),
        (closed_image, "3. Fechamento morfológico", "gray"),
        (dilated_image, "4. Dilatação", "gray"),
    ]

    if valid_candidates:
        img_contour = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(img_contour, [valid_candidates[0]], -1, (0, 255, 0), 2)

        img_rdp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.polylines(img_rdp, [rdp_approximations[0]], True, (0, 255, 255), 2)
        for point in rdp_approximations[0]:
            cv2.circle(img_rdp, (int(point[0][0]), int(point[0][1])), 8, (0, 0, 255), 15)

        stages.extend([
            (cv2.cvtColor(img_contour, cv2.COLOR_BGR2RGB), "5. Contorno entregue ao RDP", None),
            (
                cv2.cvtColor(img_rdp, cv2.COLOR_BGR2RGB),
                f"6. RDP: {len(rdp_approximations[0])} vértices",
                None,
            ),
        ])
    else:
        no_candidate = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        stages.extend([
            (no_candidate, "5. Nenhum contorno válido", None),
            (no_candidate, "6. RDP não executado", None),
        ])

    for axis, (stage_image, title, color_map) in zip(axes.flat, stages):
        axis.imshow(stage_image, cmap=color_map)
        axis.set_title(title)
        axis.axis("off")

    fig.suptitle(f"Pipeline RDP - {image_path.name}", fontsize=18)
    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    else:
        plt.show()

    plt.close(fig)

    found = bool(valid_candidates)
    vertex_count = len(rdp_approximations[0]) if found else 0
    return found, vertex_count


def main() -> None:
    if len(sys.argv) not in (2, 3):
        print("Uso: python script.py <caminho_imagem> [caminho_saida.png]", file=sys.stderr)
        sys.exit(1)

    image_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) == 3 else None

    found, vertex_count = run_rdp_pipeline(image_path, output_path)
    if found:
        print(f"{image_path.name}: {vertex_count} vértices")
    else:
        print(f"{image_path.name}: sem contorno válido")


if __name__ == "__main__":
    main()