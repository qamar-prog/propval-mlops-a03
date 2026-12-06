"""Slim Streamlit card. Talks to FastAPI over HTTP only (API_BASE_URL)."""

from __future__ import annotations

import os

import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PropVal Analytics", layout="centered")
st.title("PropVal Analytics")
st.caption(f"API: {API_BASE_URL}")
