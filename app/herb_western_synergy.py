import pandas as pd
import streamlit as st
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.DataStructs import TanimotoSimilarity
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv('data/herbal_western_combined.csv')
    
    # Clean and preprocess targets
    df['Processed_Targets'] = df['Predicted_Targets'].apply(
        lambda x: set(str(x).split(';')) if pd.notna(x) else set()
    )
    
    # Clean traditional uses - FIXED WITH CLOSING PARENTHESIS
    df['Cleaned_Traditional_Use'] = df['Traditional_Use'].fillna('').apply(
        lambda x: ' '.join(str(x).split()[:20])
    )
    
    # Create a disease list (simulated rare diseases)
    rare_diseases = [
        "Huntington's Disease", "Amyotrophic Lateral Sclerosis", "Cystic Fibrosis",
        "Duchenne Muscular Dystrophy", "Tay-Sachs Disease", "Gaucher Disease",
        "Fabry Disease", "Niemann-Pick Disease", "Prader-Willi Syndrome",
        "Angelman Syndrome", "Rett Syndrome", "Progeria"
    ]
    
    # Assign rare diseases randomly to some entries (for prototype)
    np.random.seed(42)
    disease_assignments = np.random.choice(
        rare_diseases + [""], 
        size=len(df), 
        p=[0.3/len(rare_diseases)]*len(rare_diseases) + [0.7]
    )
    df['Rare_Disease'] = disease_assignments
    
    return df, rare_diseases

# Calculate molecular fingerprint
def get_fingerprint(smiles):
    if pd.isna(smiles) or smiles == "":
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) if mol else None
    except:
        return None

# Calculate synergy score safely
def calculate_synergy_score(drug, herb, disease):
    # Initialize scores
    target_score = 0
    safety_score = 0
    
    # 1. Target Complementarity Score
    drug_targets = drug.get('Processed_Targets', set())
    herb_targets = herb.get('Processed_Targets', set())
    
    # Calculate Jaccard similarity to avoid division by zero
    intersection = len(drug_targets & herb_targets)
    union = len(drug_targets | herb_targets)
    target_similarity = intersection / union if union > 0 else 0
    
    # We want some overlap but not complete overlap
    target_score = 0.5 * (1 - target_similarity)  # Higher when targets are complementary
    
    # 2. Disease Relevance Score (simulated)
    disease_match = 1.0 if disease in herb.get('Rare_Disease', "") else 0.5
    
    # 3. Safety Score
    try:
        safety_score = 0.3 * (drug.get('QED', 0.5) + herb.get('QED', 0.5)) / 2
    except:
        safety_score = 0.3
    
    # 4. Molecular Diversity Score
    drug_fp = get_fingerprint(drug.get('SMILES', ""))
    herb_fp = get_fingerprint(herb.get('SMILES', ""))
    
    mol_similarity = 0
    if drug_fp and herb_fp:
        try:
            mol_similarity = TanimotoSimilarity(drug_fp, herb_fp)
        except:
            mol_similarity = 0
    
    # We want some diversity in molecular structure
    diversity_score = 0.2 * (1 - mol_similarity)
    
    # Final score
    total_score = (target_score + disease_match + safety_score + diversity_score) / 4
    return total_score, {
        'target_score': target_score,
        'disease_match': disease_match,
        'safety_score': safety_score,
        'diversity_score': diversity_score
    }

# Streamlit App for Feature 3
def main():
    st.title("💊🌿 Herb-Western Drug Synergy for Rare Diseases")
    st.subheader("Discover complementary combinations for challenging conditions")
    
    df, rare_diseases = load_data()
    herbs = df[df['Type'] == 'Herbal']
    western_drugs = df[df['Type'] == 'Western']
    
    # Disease selection
    disease = st.selectbox(
        "Select a Rare Disease:",
        rare_diseases,
        index=0
    )
    
    # Filter drugs and herbs relevant to this disease
    relevant_drugs = western_drugs[western_drugs['Rare_Disease'] == disease]
    relevant_herbs = herbs[herbs['Rare_Disease'] == disease]
    
    # Display disease info
    st.info(f"**Selected Disease:** {disease}")
    st.write(f"Found {len(relevant_drugs)} relevant Western drugs and {len(relevant_herbs)} relevant herbs")
    
    if len(relevant_drugs) == 0 or len(relevant_herbs) == 0:
        st.warning("Insufficient data for this disease. Showing potential combinations from all compounds.")
        relevant_drugs = western_drugs
        relevant_herbs = herbs
    
    # Generate combinations
    if st.button("Discover Synergistic Combinations"):
        results = []
        with st.spinner(f"Analyzing {len(relevant_drugs)*len(relevant_herbs)} potential combinations..."):
            for _, drug in relevant_drugs.iterrows():
                for _, herb in relevant_herbs.iterrows():
                    score, score_details = calculate_synergy_score(drug, herb, disease)
                    results.append({
                        'drug': drug['Name'],
                        'herb': herb['Name'],
                        'score': score,
                        'score_details': score_details,
                        'drug_targets': ', '.join(drug.get('Processed_Targets', set())),
                        'herb_targets': ', '.join(herb.get('Processed_Targets', set())),
                        'drug_data': drug,
                        'herb_data': herb
                    })
        
        # Sort results by score
        if results:
            results.sort(key=lambda x: x['score'], reverse=True)
            top_results = results[:10] if len(results) > 10 else results
        else:
            top_results = []
        
        # Display results
        st.subheader(f"Top Synergistic Combinations for {disease}")
        
        if not top_results:
            st.warning("No combinations found. Please try a different disease.")
            return
            
        for i, combo in enumerate(top_results):
            with st.expander(f"{i+1}. {combo['drug']} + {combo['herb']} (Score: {combo['score']:.2f})", expanded=True):
                cols = st.columns([1, 1])
                
                # Drug info
                with cols[0]:
                    st.subheader(f"💊 {combo['drug']}")
                    st.write(f"**Type:** Western Drug")
                    st.write(f"**Targets:** {combo['drug_targets']}")
                    st.write(f"**QED Score:** {combo['drug_data'].get('QED', 'N/A'):.2f}")
                    
                    # Show molecule
                    mol = Chem.MolFromSmiles(combo['drug_data'].get('SMILES', ""))
                    if mol:
                        img = Draw.MolToImage(mol, size=(300, 300))
                        st.image(img, caption=f"Structure of {combo['drug']}")
                
                # Herb info
                with cols[1]:
                    st.subheader(f"🌿 {combo['herb']}")
                    st.write(f"**Type:** Herbal Compound")
                    st.write(f"**Targets:** {combo['herb_targets']}")
                    if 'Traditional_Use' in combo['herb_data']:
                        st.write(f"**Traditional Use:** {combo['herb_data']['Traditional_Use'][:200]}...")
                    st.write(f"**QED Score:** {combo['herb_data'].get('QED', 'N/A'):.2f}")
                    
                    # Show molecule
                    mol = Chem.MolFromSmiles(combo['herb_data'].get('SMILES', ""))
                    if mol:
                        img = Draw.MolToImage(mol, size=(300, 300))
                        st.image(img, caption=f"Structure of {combo['herb']}")
                
                # Score breakdown
                st.subheader("Synergy Score Breakdown")
                score_details = combo['score_details']
                breakdown_data = {
                    'Component': ['Target Complementarity', 'Disease Relevance', 
                                 'Safety Profile', 'Molecular Diversity'],
                    'Score': [
                        score_details['target_score'], 
                        score_details['disease_match'],
                        score_details['safety_score'],
                        score_details['diversity_score']
                    ]
                }
                breakdown_df = pd.DataFrame(breakdown_data)
                
                fig, ax = plt.subplots(figsize=(10, 4))
                sns.barplot(x='Score', y='Component', data=breakdown_df, palette="viridis", ax=ax)
                ax.set_title("Score Components")
                ax.set_xlim(0, 1)
                st.pyplot(fig)
                
                # Combination visualization
                st.subheader("Combination Visualization")
                drug_mol = Chem.MolFromSmiles(combo['drug_data'].get('SMILES', ""))
                herb_mol = Chem.MolFromSmiles(combo['herb_data'].get('SMILES', ""))
                
                if drug_mol and herb_mol:
                    img = Draw.MolsToGridImage(
                        [drug_mol, herb_mol], 
                        molsPerRow=2,
                        subImgSize=(300, 300),
                        legends=[combo['drug'], combo['herb']]
                    )
                    st.image(img, caption="Combined Molecular Structures")
        
        # Show all results in a table
        if results:
            st.subheader("All Combination Scores")
            results_df = pd.DataFrame([
                {
                    'Western Drug': r['drug'],
                    'Herb': r['herb'],
                    'Total Score': r['score'],
                    'Target Score': r['score_details']['target_score'],
                    'Disease Match': r['score_details']['disease_match'],
                    'Safety Score': r['score_details']['safety_score'],
                    'Diversity Score': r['score_details']['diversity_score']
                } for r in results
            ])
            st.dataframe(results_df.sort_values('Total Score', ascending=False))

# Run the app
if __name__ == "__main__":
    main()