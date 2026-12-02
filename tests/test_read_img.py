from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest
from PIL import Image

from src import read_img


def _write_raster(path: Path, gray: np.ndarray) -> None:
    """Escribe un JPEG o PNG sintético según la extensión pedida."""
    extension = ".png" if path.suffix.lower() == ".png" else ".jpeg"
    ok, buffer = cv2.imencode(extension, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    assert ok
    path.write_bytes(buffer.tobytes())


def test_read_dicom_returns_rgb_uint8_array(dicom_file):
    # Arrange
    path = dicom_file
    # Act
    array, preview = read_img.read_dicom_file(path)
    # Assert
    assert array.dtype == np.uint8
    assert array.shape == (300, 300, 3)
    assert isinstance(preview, Image.Image)


def test_read_dicom_scales_max_value_to_255(dicom_file):
    # Arrange
    path = dicom_file
    # Act
    array, _ = read_img.read_dicom_file(path)
    # Assert
    assert array.max() == 255
    assert array.min() == 0


def test_read_jpg_returns_three_channels(jpg_file):
    # Arrange
    path = jpg_file
    # Act
    array, preview = read_img.read_jpg_file(path)
    # Assert
    assert array.ndim == 3 and array.shape[2] == 3
    assert preview.size == (300, 300)


def test_read_jpg_supports_paths_with_accents(jpg_file_unicode_path):
    # Arrange
    path = jpg_file_unicode_path
    # Act
    array, preview = read_img.read_image(path)
    # Assert
    assert array.shape == (300, 300, 3)
    assert preview.size == (300, 300)


def test_read_image_dispatches_by_extension(dicom_file, jpg_file):
    # Arrange
    paths = [dicom_file, jpg_file]
    # Act
    results = [read_img.read_image(p) for p in paths]
    # Assert
    assert all(arr.dtype == np.uint8 for arr, _ in results)


def test_read_image_rejects_unsupported_extension(tmp_path):
    # Arrange
    path = tmp_path / "notas.txt"
    path.write_text("no es una imagen")
    # Act / Assert
    with pytest.raises(ValueError, match="no soportado"):
        read_img.read_image(path)


def test_read_jpg_raises_for_missing_file(tmp_path):
    # Arrange
    path = tmp_path / "no_existe.jpg"
    # Act / Assert
    with pytest.raises(ValueError, match="No se pudo leer"):
        read_img.read_jpg_file(path)


@pytest.mark.parametrize("suffix", [".jpg", ".JPG", ".JpG", ".jpeg", ".JPEG", ".png", ".PNG"])
def test_read_image_accepts_raster_extensions_in_any_case(tmp_path, gray_gradient, suffix):
    # Arrange
    path = tmp_path / f"torax{suffix}"
    _write_raster(path, gray_gradient)
    # Act
    array, preview = read_img.read_image(path)
    # Assert
    assert array.dtype == np.uint8
    assert array.shape == (300, 300, 3)
    assert preview.size == (300, 300)


@pytest.mark.parametrize("suffix", [".dcm", ".DCM", ".Dcm"])
def test_read_image_accepts_dicom_extensions_in_any_case(tmp_path, dicom_file, suffix):
    # Arrange
    path = tmp_path / f"torax{suffix}"
    path.write_bytes(dicom_file.read_bytes())
    # Act
    array, preview = read_img.read_image(path)
    # Assert
    assert array.dtype == np.uint8
    assert array.shape == (300, 300, 3)
    assert preview.size == (300, 300)


@pytest.mark.parametrize(
    ("folder_name", "file_name"),
    [
        ("GESTIÓN Radiografías ñ", "tórax.jpeg"),
        ("SERVICIO DE IMÁGENES", "foto de tórax.JPG"),
        ("España/Ñandú", "radiografía.png"),
    ],
)
def test_read_image_accepts_unicode_and_space_paths(
    tmp_path, gray_gradient, folder_name, file_name
):
    # Arrange
    folder = tmp_path / folder_name
    folder.mkdir(parents=True)
    path = folder / file_name
    _write_raster(path, gray_gradient)
    # Act
    array, preview = read_img.read_image(path)
    # Assert
    assert array.shape == (300, 300, 3)
    assert preview.size == (300, 300)


@pytest.mark.parametrize(
    ("folder_name", "file_name"),
    [
        ("GESTIÓN Radiografías", "tórax.dcm"),
        ("Unidad Ñandú", "imagen DICOM.DCM"),
    ],
)
def test_read_dicom_accepts_unicode_and_space_paths(tmp_path, dicom_file, folder_name, file_name):
    # Arrange
    folder = tmp_path / folder_name
    folder.mkdir()
    path = folder / file_name
    path.write_bytes(dicom_file.read_bytes())
    # Act
    array, preview = read_img.read_image(path)
    # Assert
    assert array.shape == (300, 300, 3)
    assert preview.size == (300, 300)


@pytest.mark.parametrize(
    ("suffix", "payload"),
    [
        (".jpg", b""),
        (".JPG", b"no es una imagen"),
        (".jpeg", b"\xff\xd8\xff"),
        (".png", b""),
        (".PNG", b"\x00" * 16),
        (".png", b"PNG corrupto"),
    ],
)
def test_read_jpg_raises_for_empty_or_corrupted_raster(tmp_path, suffix, payload):
    # Arrange
    path = tmp_path / f"torax{suffix}"
    path.write_bytes(payload)
    # Act / Assert
    with pytest.raises(ValueError, match="No se pudo leer"):
        read_img.read_image(path)


@pytest.mark.parametrize("payload", [b"", b"no es dicom", b"\x00" * 128, b"DICM"])
def test_read_dicom_raises_for_empty_or_corrupted_file(tmp_path, payload):
    # Arrange
    path = tmp_path / "torax.dcm"
    path.write_bytes(payload)
    # Act / Assert
    with pytest.raises(pydicom.errors.InvalidDicomError):
        read_img.read_image(path)


@pytest.mark.parametrize("extension", [".txt", ".TXT", ".bmp", ".gif", ".pdf", ""])
def test_read_image_rejects_unsupported_extensions(tmp_path, extension):
    # Arrange
    name = f"archivo{extension}" if extension else "archivo_sin_extension"
    path = tmp_path / name
    path.write_bytes(b"contenido")
    # Act / Assert
    with pytest.raises(ValueError, match="no soportado"):
        read_img.read_image(path)


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".JPG"])
def test_read_image_raises_for_missing_raster(tmp_path, suffix):
    # Arrange
    path = tmp_path / f"no_existe{suffix}"
    # Act / Assert
    with pytest.raises(ValueError, match="No se pudo leer"):
        read_img.read_image(path)


@pytest.mark.parametrize("suffix", [".dcm", ".DCM"])
def test_read_image_raises_for_missing_dicom(tmp_path, suffix):
    # Arrange
    path = tmp_path / f"no_existe{suffix}"
    # Act / Assert
    with pytest.raises(FileNotFoundError):
        read_img.read_image(path)


@pytest.mark.parametrize(
    ("array", "expected"),
    [
        (np.zeros((2, 2), dtype=np.uint8), [[0, 0], [0, 0]]),
        (np.array([[0, 10]], dtype=np.uint8), [[0, 255]]),
        (np.array([[-5, 0, 5]], dtype=np.int16), [[0, 0, 255]]),
    ],
)
def test_to_uint8_scales_max_to_255_and_clips_negatives(array, expected):
    # Arrange
    # Act
    result = read_img._to_uint8(array)
    # Assert
    assert result.dtype == np.uint8
    assert result.tolist() == expected
