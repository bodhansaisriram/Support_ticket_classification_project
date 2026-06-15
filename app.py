import streamlit as st
import joblib

from src.priority import assign_priority
from src.utils import get_team
from src.preprocess import preprocess_text

st.set_page_config(
    page_title="Smart Ticket Classifier",
    page_icon="🎫",
    layout="wide"
)

@st.cache_resource
def load_model():

    model = joblib.load(
        "models/category_model.pkl"
    )

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_model()

st.title(
    "🎫 Smart Support Ticket Classification System"
)

st.markdown(
    """
    Automatically classify IT support tickets,
    assign priority levels,
    and route them to the correct team.
    """
)

ticket_text = st.text_area(
    "Enter Support Ticket",
    height=200
)

if st.button("Analyze Ticket"):

    if ticket_text.strip() == "":

        st.warning(
            "Please enter ticket text."
        )

    else:

        cleaned = preprocess_text(
            ticket_text
        )

        vector = vectorizer.transform(
            [cleaned]
        )

        category = model.predict(
            vector
        )[0]

        priority = assign_priority(
            ticket_text
        )

        team = get_team(
            category
        )

        st.success(
            "Prediction Complete"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Category",
                category
            )

        with col2:
            st.metric(
                "Priority",
                priority
            )

        with col3:
            st.metric(
                "Route To",
                team
            )

        st.subheader(
            "Ticket Text"
        )

        st.write(ticket_text)