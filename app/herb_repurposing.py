import pandas as pd
import streamlit as st
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.DataStructs import TanimotoSimilarity  # FIXED IMPORT
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import matplotlib.font_manager as fm  # For font handling

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv('data/herbal_western_combined.csv')
    
    # Clean and preprocess targets
    df['Processed_Targets'] = df['Predicted_Targets'].apply(
        lambda x: set(str(x).split(';')) if pd.notna(x) else set()
    )
    
    # Clean traditional uses
    df['Cleaned_Traditional_Use'] = df['Traditional_Use'].fillna('').apply(
        lambda x: ' '.join(str(x).split()[:20])
    )
    
    return df

# Calculate molecular fingerprint
def get_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) if mol else None

# Get a system font path that supports the characters we need
def get_system_font():
    try:
        # Try to find Arial first
        font_path = fm.findfont(fm.FontProperties(family='Arial'))
        return font_path
    except:
        try:
            # Try DejaVu Sans as fallback
            font_path = fm.findfont(fm.FontProperties(family='DejaVu Sans'))
            return font_path
        except:
            # If all else fails, return None (WordCloud will use default)
            return None

# Streamlit App for Feature 2
def main():
    st.title("🌿 Herb Repurposing Explorer")
    st.subheader("Discover New Therapeutic Uses and Targets for Herbs")
    
    df = load_data()
    herbs = df[df['Type'] == 'Herbal']
    
    # Herb selection
    herb_name = st.selectbox(
        "Select an Herb:",
        herbs['Name'].unique(),
        index=0
    )
    selected_herb = herbs[herbs['Name'] == herb_name].iloc[0]
    
    # Show herb info
    with st.expander(f"🔍 {herb_name} Information", expanded=True):
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Display molecule image
            mol = Chem.MolFromSmiles(selected_herb['SMILES'])
            if mol:
                img = Draw.MolToImage(mol, size=(300, 300))
                st.image(img, caption=f"Molecular Structure of {herb_name}")
        
        with col2:
            st.write(f"**Traditional Uses:** {selected_herb['Traditional_Use']}")
            st.write(f"**Molecular Weight:** {selected_herb['Molecular_Weight']:.2f}")
            st.write(f"**LogP:** {selected_herb['LogP']:.2f}")
            st.write(f"**QED Score:** {selected_herb['QED']:.2f}")
            st.write(f"**Lipinski Rule Pass:** {'✅' if selected_herb['Lipinski_Pass'] else '❌'}")
            
            if selected_herb['Processed_Targets']:
                st.write(f"**Known Targets:** {', '.join(selected_herb['Processed_Targets'])}")
    
    # Analysis options
    analysis_type = st.radio("Select Analysis Type:",
                             ["Find Similar Western Drugs", 
                              "Discover New Therapeutic Uses",
                              "Predict New Biological Targets"])
    
    if st.button("Analyze Herb"):
        with st.spinner(f"Discovering new applications for {herb_name}..."):
            if analysis_type == "Find Similar Western Drugs":
                # Find structurally similar Western drugs
                western_drugs = df[df['Type'] == 'Western']
                
                # Compute fingerprints
                herb_fp = get_fingerprint(selected_herb['SMILES'])
                western_fps = [get_fingerprint(smiles) for smiles in western_drugs['SMILES']]
                
                # Filter valid fingerprints
                valid_indices = [i for i, fp in enumerate(western_fps) if fp is not None]
                valid_western = western_drugs.iloc[valid_indices]
                valid_fps = [fp for fp in western_fps if fp is not None]
                
                if herb_fp and valid_fps:
                    # Calculate similarities - FIXED WITH PROPER IMPORT
                    similarities = [TanimotoSimilarity(herb_fp, fp) for fp in valid_fps]
                    valid_western['Similarity'] = similarities
                    
                    # Get top 5 similar drugs
                    top_similar = valid_western.sort_values('Similarity', ascending=False).head(5)
                    
                    # Display results
                    st.subheader(f"Western Drugs Structurally Similar to {herb_name}")
                    for i, row in top_similar.iterrows():
                        with st.container():
                            cols = st.columns([0.2, 0.3, 0.5])
                            cols[0].metric(f"#{i+1}", f"{row['Similarity']:.2f}")
                            cols[1].write(f"**{row['Name']}**")
                            cols[2].write(f"**Uses:** {row['Traditional_Use']}")
                            
                            # Show molecule comparison
                            mol1 = Chem.MolFromSmiles(selected_herb['SMILES'])
                            mol2 = Chem.MolFromSmiles(row['SMILES'])
                            img = Draw.MolsToGridImage(
                                [mol1, mol2], 
                                molsPerRow=2,
                                subImgSize=(200, 200),
                                legends=[herb_name, row['Name']]
                            )
                            st.image(img, caption="Molecular Structure Comparison")
                else:
                    st.warning("Could not calculate molecular similarity. Check SMILES strings.")
            
            elif analysis_type == "Discover New Therapeutic Uses":
                # Use NLP to find similar traditional uses
                vectorizer = TfidfVectorizer(stop_words='english')
                tfidf_matrix = vectorizer.fit_transform(df['Cleaned_Traditional_Use'])
                
                # Get herb's index
                herb_idx = df[df['Name'] == herb_name].index[0]
                
                # Calculate cosine similarities
                cosine_similarities = cosine_similarity(tfidf_matrix[herb_idx], tfidf_matrix).flatten()
                df['Use_Similarity'] = cosine_similarities
                
                # Get top similar items (excluding the herb itself)
                similar_items = df[df.index != herb_idx].sort_values('Use_Similarity', ascending=False).head(10)
                
                # Display results
                st.subheader(f"Potential New Uses for {herb_name}")
                st.caption("Based on similarity to other compounds with known therapeutic uses")
                
                # Word cloud of similar uses - FIXED FONT ISSUE
                all_text = ' '.join(similar_items['Cleaned_Traditional_Use'])
                
                # Get a system font that should work
                font_path = get_system_font()
                
                try:
                    wordcloud = WordCloud(
                        width=800, 
                        height=400, 
                        background_color='white',
                        font_path=font_path  # Specify font path
                    ).generate(all_text)
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f"Could not generate word cloud: {str(e)}")
                    st.write("Top therapeutic uses from similar compounds:")
                    for use in similar_items['Cleaned_Traditional_Use'].head(5):
                        st.write(f"- {use}")
                
                # List of similar compounds and their uses
                for i, row in similar_items.head(5).iterrows():
                    st.write(f"**{row['Name']}** ({'Herb' if row['Type']=='Herbal' else 'Drug'})")
                    st.write(f"Similarity: {row['Use_Similarity']:.2f}")
                    st.write(f"Uses: {row['Traditional_Use']}")
                    st.divider()
            
            elif analysis_type == "Predict New Biological Targets":
                # Find herbs with similar targets
                all_targets = set()
                for targets in herbs['Processed_Targets']:
                    all_targets |= targets
                
                # Create target matrix
                target_matrix = pd.DataFrame(0, index=herbs.index, columns=list(all_targets))
                for idx, targets in herbs['Processed_Targets'].items():
                    for target in targets:
                        if target in target_matrix.columns:
                            target_matrix.loc[idx, target] = 1
                
                # Train nearest neighbors model
                nn_model = NearestNeighbors(n_neighbors=5, metric='jaccard')
                nn_model.fit(target_matrix)
                
                # Find similar herbs based on target profile
                herb_idx = herbs[herbs['Name'] == herb_name].index[0]
                herb_target_vector = target_matrix.loc[herb_idx].values.reshape(1, -1)
                
                distances, indices = nn_model.kneighbors(herb_target_vector)
                similar_herbs = herbs.iloc[indices.flatten()]
                
                # Find targets in similar herbs but not in selected herb
                selected_targets = selected_herb['Processed_Targets']
                potential_targets = set()
                for _, row in similar_herbs.iterrows():
                    potential_targets |= row['Processed_Targets'] - selected_targets
                
                # Display results
                st.subheader(f"Potential New Targets for {herb_name}")
                
                if potential_targets:
                    st.write("These targets are found in similar herbs but not in this herb:")
                    for target in potential_targets:
                        st.write(f"- {target}")
                    
                    # Visualize target network
                    target_counts = {}
                    for targets in similar_herbs['Processed_Targets']:
                        for target in targets:
                            target_counts[target] = target_counts.get(target, 0) + 1
                    
                    # Create plot
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sorted_targets = sorted(target_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                    targets, counts = zip(*sorted_targets)
                    
                    sns.barplot(x=list(counts), y=list(targets), ax=ax, palette="viridis")
                    ax.set_title("Most Common Targets in Similar Herbs")
                    ax.set_xlabel("Frequency")
                    st.pyplot(fig)
                else:
                    st.info("No new potential targets found based on similar herbs' profiles")

# Run the app
if __name__ == "__main__":
    main()