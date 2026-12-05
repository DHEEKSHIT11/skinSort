"""Expo dashboard for the SkinSort decision-support API."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import requests
import streamlit as st


BACKEND_URL = os.environ.get("FASTAPI_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _prediction_request(image, values: dict[str, object]) -> requests.Response:
    files = {"image": (image.name, image.getvalue(), image.type or "image/jpeg")}
    data = {key: str(value) for key, value in values.items() if value not in (None, "")}
    return requests.post(f"{BACKEND_URL}/v1/triage", files=files, data=data, timeout=120)


def main() -> None:
    st.set_page_config(page_title="SkinSort Queue", page_icon="🩺", layout="wide")
    st.title("SkinSort")
    st.caption("Severity-aware dermatology appointment triage and queue decision support")

    try:
        health = requests.get(f"{BACKEND_URL}/readyz", timeout=5)
        if health.ok:
            st.sidebar.success("Model service ready")
        else:
            st.sidebar.error("Model service is not ready")
            st.sidebar.caption(health.text)
    except requests.RequestException:
        st.sidebar.error("Model service offline")
        st.sidebar.caption(f"Start the API at {BACKEND_URL}")

    uploaded = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png", "webp"])
    left, right = st.columns(2)
    with left:
        case_id = st.text_input("Case ID", value="expo-demo-001")
        submitted_at = st.text_input(
            "Submitted at (ISO-8601)", value=_iso(datetime.now(timezone.utc))
        )
        age = st.number_input("Age", min_value=0, max_value=120, value=35)
        sex = st.selectbox("Sex (optional threshold group)", ["", "female", "male"])
        earliest_at = st.text_input("Earliest appointment (optional ISO-8601)")
    with right:
        st.markdown("**Patient answers**")
        q_itch = st.checkbox("Itches")
        q_grew = st.checkbox("Has grown")
        q_hurt = st.checkbox("Hurts")
        q_changed = st.checkbox("Changed recently")
        q_bleed = st.checkbox("Bleeds")
        q_elevation = st.checkbox("Raised/elevated")
        latest_at = st.text_input("Latest appointment (optional ISO-8601)")

    st.warning(
        "This is decision support for clinician review. It is not a diagnosis and does not replace emergency care."
    )
    submit = st.button("Assess severity and rank", type="primary", disabled=uploaded is None)
    if not submit or uploaded is None:
        return

    values = {
        "case_id": case_id,
        "submitted_at": submitted_at,
        "age": age,
        "sex": sex,
        "earliest_at": earliest_at,
        "latest_at": latest_at,
        "q_itch": int(q_itch), "q_grew": int(q_grew), "q_hurt": int(q_hurt),
        "q_changed": int(q_changed), "q_bleed": int(q_bleed), "q_elevation": int(q_elevation),
        "now": _iso(datetime.now(timezone.utc)),
    }
    try:
        with st.spinner("Running the image model and queue policy..."):
            response = _prediction_request(uploaded, values)
        if not response.ok:
            st.error(f"The model service rejected the request ({response.status_code}).")
            st.code(response.text)
            return
        result = response.json()
    except requests.RequestException as exc:
        st.error("Could not reach the model service.")
        st.caption(str(exc))
        return

    st.subheader("Clinician review summary")
    cols = st.columns(4)
    cols[0].metric("Severity tier", result["severity_tier"].upper())
    cols[1].metric("Queue score", f"{result['score']:.1f}")
    cols[2].metric("Urgent probability", f"{result['p_urgent']:.1%}")
    cols[3].metric("Wait time", f"{result['wait_hours']:.1f} h")
    if result["safety_override"]:
        st.error("Safety override: immediate clinician review is recommended.")
    else:
        st.info("This case is ranked by severity, waiting time, and appointment-window policy.")

    st.json({
        "recommendation": result["recommendation"],
        "model_version": result["model_version"],
        "probabilities": {
            "routine": result["p_routine"],
            "priority": result["p_priority"],
            "urgent": result["p_urgent"],
        },
        "queue_explanation": {
            "severity_component": result["severity_component"],
            "wait_component": result["wait_component"],
            "deadline_component": result["deadline_component"],
            "window_component": result["window_component"],
            "window_status": result["window_status"],
        },
    })


if __name__ == "__main__":
    main()
