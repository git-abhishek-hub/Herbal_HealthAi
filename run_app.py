import streamlit as st

st.set_page_config(page_title="Herbal Health AI", layout="wide")

st.sidebar.title("🌿 Herbal Health AI")

feature = st.sidebar.radio(
    "Select Feature",
    [
        "Herbal Combination Predictor",
        "Herb Repurposing Explorer",
        "Herb-Western Synergy",
        "Novel Medicine Generator"
    ]
)

if feature == "Herbal Combination Predictor":
    from app import herbal_combination
    herbal_combination.main()

elif feature == "Herb Repurposing Explorer":
    from app import herb_repurposing
    herb_repurposing.main()

elif feature == "Herb-Western Synergy":
    from app import herb_western_synergy
    herb_western_synergy.main()

elif feature == "Novel Medicine Generator":
    from app import novel_medicine_generator
    novel_medicine_generator.main()
