"""Run streamlit run app.py after training."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import CAT, NUM

st.set_page_config(page_title="EcoType", page_icon="🌲")
st.title("EcoType")
st.subheader("Forest cover prediction")
path = Path(__file__).with_name("ecotype.pkl")
if not path.exists():
    st.info("Train EcoType with the course dataset to enable predictions.")
    st.stop()


@st.cache_resource
def load_model(filename, modified):
    """Reload when the saved model changes."""
    return joblib.load(filename)


bundle = load_model(path, path.stat().st_mtime_ns)
values = {}
with st.container():
    fields = st.columns(2)
    for i, feature in enumerate(NUM):
        unit = " (°)" if feature in ("Aspect", "Slope") else " (m)"
        if feature.startswith("Hillshade"):
            unit = " (0–255)"
        limit = {"Aspect": 360, "Slope": 90}.get(feature)
        if feature.startswith("Hillshade"):
            limit = 255
        minimum = None if feature in ("Elevation", "Vertical_Distance_To_Hydrology") else 0
        values[feature] = fields[i % 2].number_input(
            feature.replace("_", " ") + unit, min_value=minimum, max_value=limit,
            value=int(bundle["defaults"][feature]))
    for field, feature in zip(fields, CAT):
        options = bundle["options"][feature]
        default = bundle["defaults"].get(feature, options[0])
        values[feature] = field.selectbox(feature.replace("_", " "), options,
                                         index=options.index(default))
    # Any committed input edit reruns the page and clears the previous result.
    submitted = st.button("Predict forest cover", type="primary")
if submitted:
    prediction = bundle["model"].predict(pd.DataFrame([values]))
    cover = bundle["target"].inverse_transform(prediction.astype(int))[0]
    st.success(f"Predicted forest cover type: {cover}")
