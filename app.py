"""Streamlit web app: paste a movie plot and see its predicted genres."""
import streamlit as st
import pandas as pd

from src.predict import predict_genres

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬", layout="centered")

st.title("Movie Genre Classifier")
st.write(
    "Paste a movie plot below and click **Predict genres** "
    "to see the most likely genres."
)

EXAMPLE = (
    "A team of astronauts travels to a distant planet to find a new home "
    "for humanity, but they discover an alien threat."
)
plot = st.text_area("Movie plot", value=EXAMPLE, height=200)

if st.button("Predict genres"):
    if not plot.strip():
        st.warning("Please enter a movie plot first.")
        st.stop()
   
    results = predict_genres(plot)
    if not results:
            st.info("No genres confidently predicted. Try a different or longer or more detailed plot.")
            st.stop()

    st.subheader("Predicted genres")
    for genre, prob in results:
         st.write(f"**{genre}**: {prob:.0%}")

    # Bar chart: genre names as the labels, probabilities as the bar heights
    chart_data = pd.DataFrame(
        {"Probability": [prob for _, prob in results]},
        index=[genre for genre, _ in results],
    )

    st.bar_chart(chart_data)   