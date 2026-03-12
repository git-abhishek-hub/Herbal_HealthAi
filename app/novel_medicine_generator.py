import pandas as pd
import streamlit as st
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.DataStructs import TanimotoSimilarity
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import random

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv('data/herbal_western_combined.csv')
    
    # Clean and preprocess targets
    df['Processed_Targets'] = df['Predicted_Targets'].apply(
        lambda x: set(str(x).split(';')) if pd.notna(x) else set()
    )
    
    return df

# Calculate molecular fingerprint
def get_fingerprint(smiles):
    if pd.isna(smiles) or smiles == "":
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) if mol else None
    except:
        return None

# Generate novel molecules based on herbal compounds
def generate_novel_molecules(herb_smiles, num_molecules=5, mutation_rate=0.3):
    novel_molecules = []
    
    for _ in range(num_molecules):
        # Select a random herbal compound as base
        base_smiles = random.choice(herb_smiles)
        base_mol = Chem.MolFromSmiles(base_smiles)
        
        if not base_mol:
            continue
            
        # Create editable molecule
        new_mol = Chem.RWMol(base_mol)
        
        # Apply random mutations
        for _ in range(int(mutation_rate * new_mol.GetNumAtoms())):
            if new_mol.GetNumAtoms() == 0:
                break
                
            # Random mutation operations
            operation = random.choice(['add_atom', 'remove_atom', 'change_bond', 'add_ring'])
            
            try:
                if operation == 'add_atom' and new_mol.GetNumAtoms() > 0:
                    # Add a new atom connected to a random existing atom
                    atom_idx = random.randint(0, new_mol.GetNumAtoms()-1)
                    new_atom = Chem.Atom(random.choice([6, 7, 8, 9]))  # C, N, O, F
                    new_idx = new_mol.AddAtom(new_atom)
                    new_mol.AddBond(atom_idx, new_idx, random.choice([
                        Chem.BondType.SINGLE, Chem.BondType.DOUBLE
                    ]))
                
                elif operation == 'remove_atom' and new_mol.GetNumAtoms() > 1:
                    # Remove a random atom (but not the last one)
                    atom_idx = random.randint(0, new_mol.GetNumAtoms()-1)
                    new_mol.RemoveAtom(atom_idx)
                
                elif operation == 'change_bond' and new_mol.GetNumBonds() > 0:
                    # Change a random bond type
                    bond_idx = random.randint(0, new_mol.GetNumBonds()-1)
                    bond = new_mol.GetBondWithIdx(bond_idx)
                    bond.SetBondType(random.choice([
                        Chem.BondType.SINGLE, Chem.BondType.DOUBLE, 
                        Chem.BondType.TRIPLE
                    ]))
                
                elif operation == 'add_ring':
                    # Add a small ring system
                    if new_mol.GetNumAtoms() > 2:
                        atoms = random.sample(range(new_mol.GetNumAtoms()), 2)
                        if atoms[0] != atoms[1]:
                            new_mol.AddBond(atoms[0], atoms[1], Chem.BondType.SINGLE)
            except:
                continue
        
        # Convert back to regular molecule
        try:
            new_mol = new_mol.GetMol()
            Chem.SanitizeMol(new_mol)
            smiles = Chem.MolToSmiles(new_mol)
            novel_molecules.append(smiles)
        except:
            continue
    
    return novel_molecules

# Predict properties for a molecule
def predict_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return None
    
    properties = {}
    
    # Basic properties
    properties['Molecular_Weight'] = Descriptors.MolWt(mol)
    properties['LogP'] = Descriptors.MolLogP(mol)
    properties['Num_H_Donors'] = Descriptors.NumHDonors(mol)
    properties['Num_H_Acceptors'] = Descriptors.NumHAcceptors(mol)
    
    # Drug-likeness
    properties['QED'] = Descriptors.qed(mol)
    
    # Lipinski's Rule of Five
    lipinski_pass = (properties['Molecular_Weight'] <= 500 and 
                    properties['LogP'] <= 5 and 
                    properties['Num_H_Donors'] <= 5 and 
                    properties['Num_H_Acceptors'] <= 10)
    properties['Lipinski_Pass'] = lipinski_pass
    
    # Synthetic accessibility score (simplified)
    properties['SAS'] = min(1.0, 0.2 + (properties['Molecular_Weight']/1000) + (abs(properties['LogP'])/10))
    
    return properties

# Predict targets for a novel molecule
def predict_targets(novel_smiles, reference_df):
    novel_fp = get_fingerprint(novel_smiles)
    if not novel_fp:
        return set()
    
    # Calculate similarities to all reference molecules
    similarities = []
    for _, row in reference_df.iterrows():
        ref_fp = get_fingerprint(row['SMILES'])
        if ref_fp:
            try:
                similarity = TanimotoSimilarity(novel_fp, ref_fp)
                similarities.append((similarity, row['Processed_Targets']))
            except:
                continue
    
    # Get targets from most similar molecules
    if not similarities:
        return set()
    
    # Take top 3 most similar
    similarities.sort(reverse=True)
    top_targets = set()
    for sim, targets in similarities[:3]:
        top_targets |= targets
    
    return top_targets

# Filter out problematic molecules
def filter_molecules(smiles_list):
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog(params)
    
    filtered = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol and not catalog.HasMatch(mol):
            filtered.append(smiles)
    return filtered

# Streamlit App for Feature 4
def main():
    st.title("🧪 Novel Medicine Predictor")
    st.subheader("Generate and evaluate new drug candidates inspired by herbal compounds")
    
    df = load_data()
    herbs = df[df['Type'] == 'Herbal']
    
    # Herb selection
    selected_herbs = st.multiselect(
        "Select Herbs for Inspiration:",
        herbs['Name'].unique(),
        default=herbs['Name'].iloc[:2].tolist()
    )
    
    if not selected_herbs:
        st.warning("Please select at least one herb for inspiration")
        return
    
    # Get SMILES for selected herbs
    herb_smiles = herbs[herbs['Name'].isin(selected_herbs)]['SMILES'].tolist()
    
    # Generation parameters
    col1, col2 = st.columns(2)
    num_molecules = col1.slider("Number of Molecules to Generate", 5, 50, 15)
    mutation_rate = col2.slider("Mutation Rate", 0.1, 0.8, 0.4)
    
    if st.button("Generate Novel Medicines"):
        with st.spinner("Creating new drug candidates..."):
            # Generate novel molecules
            novel_smiles = generate_novel_molecules(herb_smiles, num_molecules, mutation_rate)
            
            # Filter out problematic structures
            filtered_smiles = filter_molecules(novel_smiles)
            
            if not filtered_smiles:
                st.error("No valid molecules generated. Try adjusting parameters.")
                return
                
            st.success(f"Generated {len(filtered_smiles)} novel molecules")
            
            # Predict properties and targets
            results = []
            for smiles in filtered_smiles:
                properties = predict_properties(smiles)
                if not properties:
                    continue
                    
                targets = predict_targets(smiles, df)
                
                results.append({
                    'SMILES': smiles,
                    'Properties': properties,
                    'Targets': targets
                })
            
            # Sort by QED (drug-likeness)
            results.sort(key=lambda x: x['Properties']['QED'], reverse=True)
            
            # Display top molecules
            st.subheader("Top Novel Drug Candidates")
            st.write("Sorted by drug-likeness (QED score)")
            
            for i, mol_data in enumerate(results[:5]):
                with st.expander(f"Molecule #{i+1}: {mol_data['SMILES']}", expanded=True):
                    cols = st.columns([1, 2])
                    
                    with cols[0]:
                        # Display molecule
                        mol = Chem.MolFromSmiles(mol_data['SMILES'])
                        if mol:
                            img = Draw.MolToImage(mol, size=(400, 400))
                            st.image(img, caption=f"Generated Molecule {i+1}")
                    
                    with cols[1]:
                        st.subheader("Predicted Properties")
                        props = mol_data['Properties']
                        st.metric("Drug-likeness (QED)", f"{props['QED']:.2f}")
                        st.write(f"**Molecular Weight:** {props['Molecular_Weight']:.2f}")
                        st.write(f"**LogP:** {props['LogP']:.2f}")
                        st.write(f"**H-Bond Donors:** {props['Num_H_Donors']}")
                        st.write(f"**H-Bond Acceptors:** {props['Num_H_Acceptors']}")
                        st.write(f"**Synthetic Accessibility:** {props['SAS']:.2f}")
                        st.write(f"**Lipinski Compliant:** {'✅' if props['Lipinski_Pass'] else '❌'}")
                        
                        st.subheader("Predicted Targets")
                        if mol_data['Targets']:
                            for target in list(mol_data['Targets'])[:5]:
                                st.write(f"- {target}")
                        else:
                            st.info("No targets predicted")
            
            # Visualize chemical space
            st.subheader("Chemical Space Visualization")
            st.write("Comparison of generated molecules with inspiration herbs")
            
            # Prepare data for visualization
            all_smiles = herb_smiles + [r['SMILES'] for r in results]
            labels = ["Herb"] * len(herb_smiles) + ["Generated"] * len(results)
            
            # Calculate fingerprints
            fingerprints = []
            valid_smiles = []
            valid_labels = []
            
            for i, smiles in enumerate(all_smiles):
                fp = get_fingerprint(smiles)
                if fp:
                    fingerprints.append(fp)
                    valid_smiles.append(smiles)
                    valid_labels.append(labels[i])
            
            # Convert to numpy array
            fp_matrix = np.array([list(fp.ToBitString()) for fp in fingerprints], dtype=int)
            
            # Dimensionality reduction
            pca = PCA(n_components=2)
            reduced = pca.fit_transform(fp_matrix)
            
            # Create plot
            plt.figure(figsize=(10, 8))
            
            # Plot herbs
            herb_indices = [i for i, label in enumerate(valid_labels) if label == "Herb"]
            if herb_indices:
                plt.scatter(
                    reduced[herb_indices, 0], reduced[herb_indices, 1],
                    c='green', alpha=0.7, label='Herbal Inspiration'
                )
            
            # Plot generated molecules
            gen_indices = [i for i, label in enumerate(valid_labels) if label == "Generated"]
            if gen_indices:
                plt.scatter(
                    reduced[gen_indices, 0], reduced[gen_indices, 1],
                    c='blue', alpha=0.7, label='Generated Molecules'
                )
            
            plt.title("Chemical Space of Generated Molecules")
            plt.xlabel("PCA Dimension 1")
            plt.ylabel("PCA Dimension 2")
            plt.legend()
            plt.grid(alpha=0.2)
            st.pyplot(plt)
            
            # Show all generated molecules in a table
            st.subheader("All Generated Molecules")
            gen_df = pd.DataFrame([{
                'SMILES': r['SMILES'],
                'QED': r['Properties']['QED'],
                'Molecular Weight': r['Properties']['Molecular_Weight'],
                'LogP': r['Properties']['LogP'],
                'Lipinski Compliant': r['Properties']['Lipinski_Pass'],
                'Num Targets': len(r['Targets'])
            } for r in results])
            
            st.dataframe(gen_df.sort_values('QED', ascending=False))

# Run the app
if __name__ == "__main__":
    main()