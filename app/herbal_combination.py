import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.DataStructs import TanimotoSimilarity
from itertools import combinations
import numpy as np

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv('data/herbal_western_combined.csv')
    
    # Clean and preprocess targets - FIXED SYNTAX
    df['Processed_Targets'] = df['Predicted_Targets'].apply(
        lambda x: set(str(x).split(';')) if pd.notna(x) else set()
    )
    
    # Separate herbs and western drugs
    herbs = df[df['Type'] == 'Herbal']
    western = df[df['Type'] == 'Western']
    return herbs, western

# Calculate molecular fingerprint
def get_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) if mol else None

# Calculate combo similarity score
def calculate_combo_score(western_drug, herb_combo):
    # 1. Target similarity (Jaccard index)
    western_targets = western_drug['Processed_Targets']
    combo_targets = set().union(*[herb['Processed_Targets'] for herb in herb_combo])
    target_sim = len(western_targets & combo_targets) / len(western_targets | combo_targets) if western_targets else 0
    
    # 2. Molecular similarity (Tanimoto)
    fp_western = get_fingerprint(western_drug['SMILES'])
    if fp_western:
        mol_sim = np.mean([
            TanimotoSimilarity(fp_western, get_fingerprint(herb['SMILES']))
            for herb in herb_combo if get_fingerprint(herb['SMILES'])
        ])
    else:
        mol_sim = 0
    
    # 3. QED score comparison
    qed_diff = 1 - abs(western_drug['QED'] - np.mean([herb['QED'] for herb in herb_combo]))
    
    # Weighted final score
    return 0.5*target_sim + 0.3*mol_sim + 0.2*qed_diff

# Streamlit App
def main():
    st.title("🌿 Herbal Combination Predictor")
    st.subheader("Find herbal alternatives to Western medicines")
    
    herbs, western = load_data()
    
    # Western drug selection
    western_drug = st.selectbox(
        "Select a Western Drug:",
        western['Name'],
        index=0
    )
    selected_western = western[western['Name'] == western_drug].iloc[0]
    
    # Show selected drug info
    with st.expander("Selected Western Drug Info"):
        st.write(f"**Targets:** {', '.join(selected_western['Processed_Targets'])}")
        st.write(f"**Molecular Weight:** {selected_western['Molecular_Weight']}")
        if pd.notna(selected_western['Traditional_Use']):
            st.write(f"**Traditional Use:** {selected_western['Traditional_Use']}")
    
    # Find alternatives
    if st.button("Find Herbal Alternatives"):
        st.info("Analyzing herb combinations...")
        
        # Generate 2-herb combinations
        herb_combos = list(combinations(herbs.to_dict('records'), 2))
        results = []
        
        # Calculate scores
        for combo in herb_combos:
            score = calculate_combo_score(selected_western, combo)
            results.append({
                'herbs': [h['Name'] for h in combo],
                'score': score,
                'targets': ', '.join(set().union(*[h['Processed_Targets'] for h in combo])),
                'combo_data': combo
            })
        
        # Sort and get top 5
        top_combos = sorted(results, key=lambda x: x['score'], reverse=True)[:5]
        
        # Display results
        st.subheader("Top Herbal Alternatives")
        for i, combo in enumerate(top_combos):
            with st.container():
                cols = st.columns([0.1, 0.3, 0.6])
                cols[0].metric(f"#{i+1}", f"{combo['score']:.2f}")
                cols[1].write(f"**{' + '.join(combo['herbs'])}**")
                cols[2].write(f"Targets: {combo['targets']}")
                
                # Show molecule images
                mols = [Chem.MolFromSmiles(h['SMILES']) for h in combo['combo_data']]
                img = Draw.MolsToGridImage(
                    [m for m in mols if m is not None], 
                    molsPerRow=2,
                    subImgSize=(200,200),
                    legends=[h['Name'] for h in combo['combo_data']]
                )
                st.image(img, caption=f"Molecular structures of {' + '.join(combo['herbs'])}")

# Run the app
if __name__ == "__main__":
    main()