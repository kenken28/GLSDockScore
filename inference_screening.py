"""
Inference Script for Uni-Mol Docking v2 with Score Module
Screens multiple ligands against a single protein target
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
import random
import sys
import torch
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Dict
from torch.distributions import Normal
from tqdm import tqdm
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset
from scipy.spatial.transform import Rotation
from scipy.spatial import distance_matrix

# Import Uni-Mol modules
sys.path.append('./Uni-Mol/unimol_docking_v2')
from unicore.data import Dictionary
from unimol.models.docking_pose_v2_with_score import DockingPoseV2WithScoreModel


def calc_inertia_tensor(new_coord, mass=None):
    """  This function calculates the Elements of inertia tensor for the
    center-moved coordinates.
    """
    if mass is None:
        mass = 1.0
    I_xx = (mass * np.sum(np.square(new_coord[:, 1:3:1]), axis=1)).sum()
    I_yy = (mass * np.sum(np.square(new_coord[:, 0:3:2]), axis=1)).sum()
    I_zz = (mass * np.sum(np.square(new_coord[:, 0:2:1]), axis=1)).sum()
    I_xy = (-1 * mass * np.prod(new_coord[:, 0:2:1], axis=1)).sum()
    I_yz = (-1 * mass * np.prod(new_coord[:, 1:3:1], axis=1)).sum()
    I_xz = (-1 * mass * np.prod(new_coord[:, 0:3:2], axis=1)).sum()
    I = np.array([[I_xx, I_xy, I_xz],
                  [I_xy, I_yy, I_yz],
                  [I_xz, I_yz, I_zz]])
    return I


def realigncoordinates(coord, pocket_coord):
    pocket_coordinates = pocket_coord.copy()
    coordinates = coord.copy()
    coordinates = coordinates - coordinates.mean(axis=0)
    pocket_coordinates = pocket_coordinates - pocket_coordinates.mean(axis=0)

    D = calc_inertia_tensor(coordinates)
    I, E = np.linalg.eigh(D)

    D_poc = calc_inertia_tensor(pocket_coordinates)
    I_poc, E_poc = np.linalg.eigh(D_poc)

    _R, _score = Rotation.align_vectors(E[:, :].T, E_poc[:, :].T)
    new_coordinates = np.dot(coordinates, _R.as_matrix())

    return new_coordinates, pocket_coordinates


class InferenceDataset(Dataset):
    """Dataset for model inference."""
    def __init__(self,
                 ligand_data: List[Dict],
                 pocket_atoms: List[str],
                 pocket_coords: np.ndarray,
                 mol_dict: Dictionary,
                 pocket_dict: Dictionary,
                 conf_size: int = 10,
                 removeHs: bool = True):
        self.ligand_data = ligand_data
        self.pocket_atoms = pocket_atoms
        self.pocket_coords = pocket_coords
        self.mol_dict = mol_dict
        self.pocket_dict = pocket_dict
        self.conf_size = conf_size
        self.removeHs = removeHs
        self.pocket_atom_preprocess()

    def pocket_atom_preprocess(self):
        self.pocket_atoms = np.array([atom[0] for atom in self.pocket_atoms])
        if self.removeHs:
            mask_hydrogen = self.pocket_atoms != "H"
            self.pocket_atoms = self.pocket_atoms[mask_hydrogen]
            self.pocket_coords = self.pocket_coords[mask_hydrogen]
        self.pocket_coords = self.pocket_coords - self.pocket_coords.mean(axis=0)

    def __len__(self):
        return len(self.ligand_data) * self.conf_size

    def __getitem__(self, idx):
        """Get a single sample."""
        ligand_idx = idx // self.conf_size
        conf_idx = idx % self.conf_size

        ligand = self.ligand_data[ligand_idx]

        atoms = np.array(ligand['atoms'])
        coords = ligand['coordinates'][conf_idx]
        if self.removeHs:
            mask_hydrogen = atoms != "H"
            atoms = atoms[mask_hydrogen]
            coords = coords[mask_hydrogen]
        # coords = coords - coords.mean(axis=0)
        normal_coordinates, normal_pocket_coordinates = realigncoordinates(coords, self.pocket_coords)

        # Tokenize ligand atoms
        mol_tokens = [self.mol_dict.bos()] + \
                     [self.mol_dict.index(atom) for atom in atoms] + \
                     [self.mol_dict.eos()]

        # Get ligand coordinates
        mol_coords = np.vstack([
            np.zeros((1, 3)),  # BOS
            normal_coordinates,
            np.zeros((1, 3))   # EOS
        ]).astype(np.float32)

        # Tokenize pocket atoms
        pocket_tokens = [self.pocket_dict.bos()] + \
                       [self.pocket_dict.index(atom) for atom in self.pocket_atoms] + \
                       [self.pocket_dict.eos()]

        # Get pocket coordinates
        pocket_coords_full = np.vstack([
            np.zeros((1, 3)),  # BOS
            normal_pocket_coordinates,
            np.zeros((1, 3))   # EOS
        ]).astype(np.float32)

        return {
            'ligand_idx': ligand_idx,
            'conf_idx': conf_idx,
            'identifier': ligand['identifier'],
            'smiles': ligand['smiles'],
            'mol_tokens': np.array(mol_tokens, dtype=np.int64),
            'mol_coords': mol_coords,
            'pocket_tokens': np.array(pocket_tokens, dtype=np.int64),
            'pocket_coords': pocket_coords_full,
        }

    def collate_fn(self, samples: List[Dict]) -> Dict:
        """Collate samples into a batch."""
        if len(samples) == 0:
            return {}

        # Get max lengths
        max_mol_len = max([len(s['mol_tokens']) for s in samples])
        max_pocket_len = max([len(s['pocket_tokens']) for s in samples])

        batch_size = len(samples)

        # Initialize tensors
        mol_tokens = torch.zeros(batch_size, max_mol_len, dtype=torch.long)
        mol_coords = torch.zeros(batch_size, max_mol_len, 3, dtype=torch.float32)
        mol_distance = torch.zeros(batch_size, max_mol_len, max_mol_len, dtype=torch.float32)
        mol_edge_type = torch.zeros(batch_size, max_mol_len, max_mol_len, dtype=torch.long)

        pocket_tokens = torch.zeros(batch_size, max_pocket_len, dtype=torch.long)
        pocket_coords = torch.zeros(batch_size, max_pocket_len, 3, dtype=torch.float32)
        pocket_distance = torch.zeros(batch_size, max_pocket_len, max_pocket_len, dtype=torch.float32)
        pocket_edge_type = torch.zeros(batch_size, max_pocket_len, max_pocket_len, dtype=torch.long)

        ligand_indices = []
        conf_indices = []
        identifiers = []
        smiles_list = []

        for i, sample in enumerate(samples):
            mol_len = len(sample['mol_tokens'])
            pocket_len = len(sample['pocket_tokens'])

            # Fill molecule data
            mol_tokens[i, :mol_len] = torch.from_numpy(sample['mol_tokens'])
            mol_coords[i, :mol_len] = torch.from_numpy(sample['mol_coords'])

            # Calculate molecule distances (skip paddings)
            dist = distance_matrix(sample['mol_coords'], sample['mol_coords']).astype(np.float32)
            mol_distance[i, 1:mol_len-1, 1:mol_len-1] = torch.from_numpy(dist)[1:-1, 1:-1]

            # Calculate molecule edge types
            mol_tok = torch.from_numpy(sample['mol_tokens'])
            edge_type = mol_tok.unsqueeze(-1) * len(self.mol_dict) + mol_tok.unsqueeze(0)
            mol_edge_type[i, :mol_len, :mol_len] = edge_type

            # Fill pocket data
            pocket_tokens[i, :pocket_len] = torch.from_numpy(sample['pocket_tokens'])
            pocket_coords[i, :pocket_len] = torch.from_numpy(sample['pocket_coords'])

            # Calculate pocket distances (skip paddings)
            dist = distance_matrix(sample['pocket_coords'], sample['pocket_coords']).astype(np.float32)
            pocket_distance[i, 1:pocket_len-1, 1:pocket_len-1] = torch.from_numpy(dist)[1:-1, 1:-1]

            # Calculate pocket edge types
            pocket_tok = torch.from_numpy(sample['pocket_tokens'])
            edge_type = pocket_tok.unsqueeze(-1) * len(self.pocket_dict) + pocket_tok.unsqueeze(0)
            pocket_edge_type[i, :pocket_len, :pocket_len] = edge_type

            ligand_indices.append(sample['ligand_idx'])
            conf_indices.append(sample['conf_idx'])
            identifiers.append(sample['identifier'])
            smiles_list.append(sample['smiles'])

        return {
            'net_input': {
                'mol_src_tokens': mol_tokens,
                'mol_src_coord': mol_coords,
                'mol_src_distance': mol_distance,
                'mol_src_edge_type': mol_edge_type,
                'pocket_src_tokens': pocket_tokens,
                'pocket_src_coord': pocket_coords,
                'pocket_src_distance': pocket_distance,
                'pocket_src_edge_type': pocket_edge_type,
            },
            'ligand_indices': ligand_indices,
            'conf_indices': conf_indices,
            'identifiers': identifiers,
            'smiles': smiles_list,
        }


def load_prepared_data(prepared_data_path: str):
    """
    Load prepared data from file.

    Args:
        prepared_data_path: Path to prepared data pickle file

    Returns:
        Dictionary with prepared data
    """
    print(f"Loading prepared data from: {prepared_data_path}")

    if not os.path.exists(prepared_data_path):
        raise FileNotFoundError(f"Prepared data file not found: {prepared_data_path}")

    with open(prepared_data_path, 'rb') as f:
        prepared_data = pickle.load(f)

    print(f"  Loaded {len(prepared_data['ligand_data'])} ligands")
    print(f"  Conformations per ligand: {prepared_data['conf_size']}")
    print(f"  Pocket atoms: {len(prepared_data['pocket_atoms'])}")

    return prepared_data


def clash_fix(predicted_ligand, input_protein, workers=16):
    input_protein = [input_protein] * len(predicted_ligand)
    input_content = zip(predicted_ligand, input_protein)

    with Pool(workers) as pool:
        for inner_output in tqdm(
            pool.imap(single_clash_fix, input_content), total=len(predicted_ligand)
        ):
            if not inner_output:
                print("fail to clash fix")
    return predicted_ligand


def single_clash_fix(input_content, python_env="/t9k/mnt/.conda/envs/uni/bin/python"):
    input_ligand, pocket_mol = input_content
    output_ligand = os.path.join(os.path.dirname(input_ligand), 'out_' + os.path.basename(input_ligand))
    script_path = "./unimol/scripts/6tsr.py"
    cmd = "{} {} --input-ligand {} --output-ligand {} --pocket-mol {} --num-6t-trials 5".format(
        python_env, script_path, input_ligand, output_ligand, pocket_mol
    )
    os.system(cmd)
    return True


def seed_everything(seed) -> int:
    if not isinstance(seed, int):
        seed = int(seed)
    # os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def run_inference_from_prepared(
    prepared_data_path: str,
    checkpoint_path: str,
    output_dir: str,
    batch_size: int = 8,
    device: str = 'cuda',
):
    """
    Run inference using prepared data.

    Args:
        prepared_data_path: Path to prepared data pickle file
        checkpoint_path: Path to model checkpoint (.pt file)
        output_dir: Output directory for results
        top_n: Number of top ligands to save as SDF files
        batch_size: Batch size for inference
        device: Device to run inference on ('cuda' or 'cpu')
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("Uni-Mol Docking v2 Screening Inference")
    print("=" * 80)

    # Step 1: Load dictionaries
    print("\n[1/4] Loading dictionaries...")
    script_dir = Path(__file__).parent
    mol_dict_path = "./dataset/dict_mol.txt"
    pocket_dict_path = "./dataset/dict_pkt.txt"
    mol_dict = Dictionary.load(str(mol_dict_path))
    pocket_dict = Dictionary.load(str(pocket_dict_path))
    mol_dict.add_symbol("[MASK]", is_special=True)
    pocket_dict.add_symbol("[MASK]", is_special=True)
    print(f"  Molecule dictionary: {len(mol_dict)} types")
    print(f"  Pocket dictionary: {len(pocket_dict)} types")

    # Step 2: Load prepared data
    print("\n[2/4] Loading prepared data...")
    prepared_data = load_prepared_data(prepared_data_path)

    pocket_atoms = prepared_data['pocket_atoms']
    pocket_coords = prepared_data['pocket_coords']
    ligand_data = prepared_data['ligand_data']
    conf_size = prepared_data['conf_size']

    # Calculate holo center coordinates (pocket center)
    holo_center_coords = np.mean(pocket_coords, axis=0).astype(np.float32)
    print(f"  Holo center: [{holo_center_coords[0]:.2f}, {holo_center_coords[1]:.2f}, {holo_center_coords[2]:.2f}]")

    # Step 3: Create dataset
    print("\n[3/4] Creating inference dataset and dataloader...")
    dataset = InferenceDataset(
        ligand_data=ligand_data,
        pocket_atoms=pocket_atoms,
        pocket_coords=pocket_coords,
        mol_dict=mol_dict,
        pocket_dict=pocket_dict,
        conf_size=conf_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=4,
        pin_memory=True if device == 'cuda' else False,
    )

    print(f"  Total samples (ligands × conformations): {len(dataset)}")
    print(f"  Number of batches: {len(dataloader)}")
    print(f"  Batch size: {batch_size}")

    # Step 4: Load model
    print(f"\n[4/4] Loading model checkpoint from {checkpoint_path}...")
    state = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=False)
    args = argparse.Namespace(**state['args'])
    args.data = str(script_dir / "example_data")  # Set data path for dictionaries

    model = DockingPoseV2WithScoreModel(args, mol_dict, pocket_dict)
    model.load_state_dict(state['model'], strict=False)
    model.eval()

    if device == 'cuda' and torch.cuda.is_available():
        model = model.cuda()
        print("  Model loaded on GPU")
    else:
        device = 'cpu'
        print("  Model loaded on CPU")

    # Run inference
    print("\nRunning inference...")
    results = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, total=len(dataloader), desc="Processing batches")):
            if len(batch) == 0:
                continue

            # Move to device
            if device == 'cuda':
                for key in batch['net_input']:
                    batch['net_input'][key] = batch['net_input'][key].cuda()

            # Forward pass
            outputs = model(**batch['net_input'], features_only=True)
            score_predict = outputs[4]

            for b in range(len(batch['identifiers'])):
                results.append({
                    'identifier': batch['identifiers'][b],
                    'smiles': batch['smiles'][b],
                    'ligand_idx': batch['ligand_indices'][b],
                    'score': score_predict[b].item(),
                })


    # Process results
    print("\nProcessing results...")
    df_results = pd.DataFrame(results)
    df_results = df_results[['ligand_idx', 'identifier', 'smiles', 'score']]

    # For each ligand, keep only the conformation with the best score
    print("  Selecting best conformation for each ligand...")
    df_best_max = df_results.groupby("identifier", as_index=False).max()
    df_best_max = df_best_max.rename(columns={'score': 'score_max'})

    df_best_mean = df_results[['identifier', 'score']].groupby("identifier", as_index=False).mean()
    df_best_mean = df_best_mean.rename(columns={'score': 'score_mean'})
    df_best = pd.merge(df_best_max, df_best_mean, on='identifier', how='inner')

    # Sort by score (descending for larger = better)
    df_best = df_best.sort_values('score_mean', ascending=False)

    # Save full results
    output_csv = os.path.join(output_dir, 'screening_results.csv')
    df_best.to_csv(output_csv, index=False)
    print(f"  Saved results to: {output_csv}")

    print("\n" + "=" * 80)
    print("Inference completed successfully!")
    print("=" * 80)
    print(f"\nResults summary:")
    print(f"  Best score: {df_best['score_mean'].max():.4f}")
    print(f"  Worst score: {df_best['score_mean'].min():.4f}")
    print(f"  Mean score: {df_best['score_mean'].mean():.4f}")
    print(f"\nOutput files:")
    print(f"  Results CSV: {output_csv}")


def combine_output_df(data_dir):
    df_list = []
    for folder in tqdm(os.listdir(data_dir)):
        csv_path = os.path.join(data_dir, folder, 'screening_results.csv')
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            df_list.append(df)
    print(f'Proceesed {len(df_list)} data files.')
    df = pd.concat(df_list)
    df.sort_values('score_mean', ascending=False, inplace=True, ignore_index=True)
    save_path = os.path.join(data_dir, f'screening_results_combined.csv')
    df.to_csv(save_path)
    print(f"Saved combined results to: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Uni-Mol Docking v2 Screening Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--checkpoint', type=str, default="./checkpoints/docking_score_regression/checkpoint_final.pt",
                       help='Path to model checkpoint (.pt file)')
    parser.add_argument('--prepared-data', type=str, default="./dataset/screening_ligands",
                        help='Path to prepared data file (.pkl) or directory containing multiple data files')
    parser.add_argument('--output', type=str, default='./screening_results',
                       help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for inference')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run inference on')

    args = parser.parse_args()
    seed_everything(42)

    if os.path.isdir(args.prepared_data):
        os.makedirs(args.output, exist_ok=True)
        for filename in sorted(os.listdir(args.prepared_data)):
            if filename.startswith("PubChemLite_") and filename.endswith(".pkl"):
                output_dir = os.path.join(args.output, filename.split(".")[0])
                if not os.path.exists(output_dir):
                    print(f"************************* Processing {filename}... *************************")
                    pkl_file = os.path.join(args.prepared_data, filename)
                    run_inference_from_prepared(
                        prepared_data_path=pkl_file,
                        checkpoint_path=args.checkpoint,
                        output_dir=output_dir,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
        combine_output_df(args.output)
    else:
        run_inference_from_prepared(
            prepared_data_path=args.prepared_data,
            checkpoint_path=args.checkpoint,
            output_dir=args.output,
            batch_size=args.batch_size,
            device=args.device,
        )


if __name__ == '__main__':
    main()


