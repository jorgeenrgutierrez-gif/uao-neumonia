"""Vista web (Streamlit): réplica del flujo de la interfaz Tkinter.

Regla de dependencia: este módulo SOLO conoce `src.integrator`. No importa
TensorFlow, Keras ni `src.load_model`.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

# Permite ejecutar `streamlit run web/app.py` desde la raíz del repositorio.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import integrator  # noqa: E402

SUPPORTED_TYPES = ["dcm", "jpg", "jpeg", "png"]
CSV_PATH = "historial.csv"


def _load_uploaded(uploaded) -> tuple:
    """Copia la carga a un temporal con su extensión y la lee con el integrador."""
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)
    try:
        return integrator.load_image(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _clear_state() -> None:
    """Restablece el estado de la sesión (equivalente al botón Borrar)."""
    for key in (
        "array",
        "original",
        "prediction",
        "fingerprint",
        "pdf_bytes",
        "pdf_name",
    ):
        st.session_state.pop(key, None)
    st.session_state["patient_id"] = ""
    st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1


def _init_state() -> None:
    """Crea los valores iniciales del estado de la sesión."""
    defaults = {
        "array": None,
        "original": None,
        "prediction": None,
        "fingerprint": None,
        "pdf_bytes": None,
        "pdf_name": None,
        "report_id": 0,
        "patient_id": "",
        "uploader_version": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def main() -> None:
    st.set_page_config(page_title="Detección de neumonía", layout="wide")
    _init_state()

    st.title("Herramienta para la detección rápida de neumonía")
    st.caption(
        "SOFTWARE PARA EL APOYO AL DIAGNÓSTICO MÉDICO DE NEUMONÍA. "
        "No reemplaza el diagnóstico de un profesional de la salud."
    )

    patient_id = st.text_input("Cédula paciente:", key="patient_id")

    uploader_key = f"uploader_{st.session_state['uploader_version']}"
    uploaded = st.file_uploader(
        "Imagen radiográfica (.dcm, .jpg, .jpeg, .png)",
        type=SUPPORTED_TYPES,
        key=uploader_key,
    )

    if uploaded is None:
        if st.session_state["fingerprint"] is not None:
            # Se quitó el archivo: se descarta la imagen y la predicción previa.
            for key in ("array", "original", "prediction", "fingerprint"):
                st.session_state[key] = None
    else:
        fingerprint = (uploaded.name, uploaded.size)
        if st.session_state["fingerprint"] != fingerprint:
            try:
                array, original = _load_uploaded(uploaded)
            except ValueError as exc:
                st.error(str(exc))
                for key in ("array", "original", "prediction", "fingerprint"):
                    st.session_state[key] = None
            else:
                st.session_state["array"] = array
                st.session_state["original"] = original
                st.session_state["prediction"] = None
                st.session_state["fingerprint"] = fingerprint
                st.session_state["pdf_bytes"] = None
                st.session_state["pdf_name"] = None

    col_predict, col_save, col_pdf, col_delete = st.columns(4)
    with col_predict:
        predict = st.button(
            "Predecir",
            type="primary",
            width="stretch",
            disabled=st.session_state["array"] is None,
        )
    with col_save:
        save = st.button("Guardar", width="stretch")
    with col_pdf:
        make_pdf = st.button("PDF", width="stretch")
    with col_delete:
        st.button("Borrar", width="stretch", on_click=_clear_state)

    if predict:
        try:
            st.session_state["prediction"] = integrator.predict(st.session_state["array"])
        except FileNotFoundError as exc:
            st.error(str(exc))

    prediction = st.session_state["prediction"]

    if save:
        if prediction is None:
            st.info("Primero ejecute una predicción.")
        else:
            integrator.save_result_csv(
                patient_id, prediction.label, prediction.probability, CSV_PATH
            )
            st.success("Los datos se guardaron con éxito.")

    if make_pdf:
        if prediction is None:
            st.info("Primero ejecute una predicción.")
        else:
            report_id = st.session_state["report_id"]
            pdf_path = Path(f"Reporte{report_id}.pdf")
            integrator.export_pdf(patient_id, st.session_state["original"], prediction, pdf_path)
            st.session_state["report_id"] = report_id + 1
            st.session_state["pdf_bytes"] = pdf_path.read_bytes()
            st.session_state["pdf_name"] = pdf_path.name

    col_img, col_heat = st.columns(2)
    with col_img:
        st.subheader("Imagen radiográfica")
        if st.session_state["original"] is not None:
            st.image(st.session_state["original"], width="stretch")
        else:
            st.info("Cargue una imagen para comenzar.")

    with col_heat:
        st.subheader("Imagen con heatmap")
        if prediction is not None:
            st.image(prediction.heatmap, width="stretch")
        else:
            st.info("El mapa de calor aparecerá después de predecir.")

    if prediction is not None:
        st.subheader("Resultado")
        st.write(f"**Clase:** {prediction.label}")
        st.write(f"**Probabilidad:** {prediction.probability:.2f}%")

    if st.session_state["pdf_bytes"] is not None:
        st.download_button(
            "Descargar PDF",
            data=st.session_state["pdf_bytes"],
            file_name=st.session_state["pdf_name"],
            mime="application/pdf",
            width="stretch",
        )


if __name__ == "__main__":
    main()
