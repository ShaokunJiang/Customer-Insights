"""Helpers for Streamlit pages to call the FastAPI server.

"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def _request(method, path, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the API. Start it with: `uvicorn main:app --reload`")
        return None
    except requests.exceptions.Timeout:
        st.error("The API took too long to respond.")
        return None
    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")
        return None

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"API error ({response.status_code}): {detail}")
        return None

    try:
        return response.json()
    except ValueError:
        st.error("The API sent back something that isn't JSON.")
        return None


def api_get(path, **params):
    """GET path with query params; params set to None are left out."""
    params = {key: value for key, value in params.items() if value is not None}
    return _request("GET", path, params=params)


def api_post(path, json=None, files=None):
    """POST a JSON body or files."""
    return _request("POST", path, json=json, files=files)