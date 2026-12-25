"""Run: python -m streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
import database
from recommendation import Recommender

st.set_page_config(page_title="Medicine Recommendation System", layout="wide")
st.title("Medicine Recommendation System")
st.write("Read a prescription with OCR and explore computationally similar medicine records.")
st.warning(config.DISCLAIMER)


@st.cache_resource
def load_model():
    return Recommender.load()


try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

query, confidence = "", None
upload = st.file_uploader("Prescription image", type=["png", "jpg", "jpeg"])
if upload:
    st.image(upload, width=400)
    try:
        import ocr_extraction
        lines, stages, blurry = ocr_extraction.extract(upload.getvalue())
        with st.expander("Preprocessing stages"):
            for name, image in stages.items():
                st.image(image, caption=name, width=400)
        if blurry:
            st.warning("The image may be blurry. Check every word.")
        if not lines:
            st.error("No readable text. Type the name below after checking the prescription.")
        else:
            st.subheader("Extracted text")
            st.text("\n".join(f"{line['confidence']:5.1f}%  {line['text']}" for line in lines))
            pick = st.selectbox("Which line has the medicine name?", range(len(lines)),
                                format_func=lambda i: lines[i]["text"])
            query, confidence = lines[pick]["text"], lines[pick]["confidence"]
            if confidence < config.LOW_OCR_CONFIDENCE:
                st.warning("Low OCR confidence. Type the name yourself below.")
                query = ""
    except Exception as error:
        st.error(str(error))

manual = st.text_input("Type or correct the medicine name")
query = manual or query

if query:
    st.write("Name being searched:", query)
    matches = model.match(query)
    if not matches:
        st.error("Unknown medicine. No recommendation is made.")
        st.stop()
    choice = st.selectbox(
        "Confirm the exact medicine", matches, index=None,
        format_func=lambda m: f"{model.df.name[m[0]]} | {model.df.composition[m[0]]} (match {m[1]})")
    if choice and st.button("Show similar records"):
        row, score = choice
        record = model.df.iloc[row]
        st.subheader(record["name"])
        st.write({k: record[k] for k in ["composition", "uses", "side_effects", "manufacturer", "dosage_form"]})
        if model.clusters is not None:
            st.caption(f"K-Means cluster: {model.clusters[row]}")
        results = model.recommend(row)
        if results:
            st.subheader("Computationally similar candidates")
            st.dataframe(results, hide_index=True)
        else:
            st.info("No candidate passed the similarity threshold.")
        try:
            database.save_search(query if not upload else record["name"], int(record["id"]), score,
                                 [(r["id"], r["similarity"]) for r in results], confidence)
        except Exception as error:
            st.caption(f"History not saved: {error}")
        st.warning(config.DISCLAIMER)
