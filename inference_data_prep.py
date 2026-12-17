import os
import json
import pickle
import argparse
import numpy as np
import pandas as pd
from biopandas.pdb import PandasPdb
from multiprocessing import Pool, cpu_count, TimeoutError
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolAlign import AlignMolConformers
from typing import List, Tuple
from tqdm import tqdm


def calculated_docking_grid_sdf(ligand_path, add_size=10):
    """Calculate docking grid given the docked ligand path"""
    output_grid = f'{os.path.splitext(ligand_path)[0]}.json'
    add_size = add_size
    mol = Chem.MolFromMolFile(str(ligand_path), sanitize=False)
    coords = mol.GetConformer(0).GetPositions().astype(np.float32)
    min_xyz = [min(coord[i] for coord in coords) for i in range(3)]
    max_xyz = [max(coord[i] for coord in coords) for i in range(3)]
    center = np.mean(coords, axis=0)
    size = [abs(max_xyz[i] - min_xyz[i]) for i in range(3)]
    center_x, center_y, center_z = center
    size_x, size_y, size_z = size
    size_x = size_x + add_size
    size_y = size_y + add_size
    size_z = size_z + add_size
    grid_info = {
        "center_x": float(center_x),
        "center_y": float(center_y),
        "center_z": float(center_z),
        "size_x": float(size_x),
        "size_y": float(size_y),
        "size_z": float(size_z)
    }
    with open(output_grid, 'w') as f:
        json.dump(grid_info, f, indent=4)
    print('Center: ({:.6f}, {:.6f}, {:.6f})'.format(center_x, center_y, center_z))
    print('Size: ({:.6f}, {:.6f}, {:.6f})'.format(size_x, size_y, size_z))
    return output_grid


class ProteinProcessor:
    """Extract and process protein pocket from PDB file."""

    def __init__(self,
                 main_atoms: List[str] = ["N", "CA", "C", "O", "H"],
                 allow_pocket_atoms: List[str] = ['C', 'H', 'N', 'O', 'S']):
        self.main_atoms = main_atoms
        self.allow_pocket_atoms = allow_pocket_atoms

    def find_residues_in_pocket(self, pocket: dict, pdf) -> Tuple:
        """Find residues within the pocket grid."""
        def _get_vertex(pocket: dict, axis: str) -> tuple:
            return (
                pocket[f"center_{axis}"] - pocket[f"size_{axis}"] / 2,
                pocket[f"center_{axis}"] + pocket[f"size_{axis}"] / 2
            )
        min_x, max_x = _get_vertex(pocket, "x")
        min_y, max_y = _get_vertex(pocket, "y")
        min_z, max_z = _get_vertex(pocket, "z")
        min_array = np.array([min_x, min_y, min_z]).reshape(1,3)
        max_array = np.array([max_x, max_y, max_z]).reshape(1,3)
        patoms, pcoords, residues = [], np.empty((0,3)), []
        for i in range(len(pdf)):
            atom_info = pdf.iloc[i]
            _rescoor = np.array(atom_info[['x_coord','y_coord','z_coord']].values).reshape(-1,3)
            mapping = (_rescoor > min_array) & (_rescoor < max_array)
            if (mapping.sum(-1) == 3).sum() > 0:
                patoms += [atom_info['atom_name']]
                pcoords = np.concatenate((pcoords, _rescoor), axis=0)
                residues += [str(atom_info['chain_id'])+str(atom_info['residue_number'])]
        return patoms, pcoords, residues

    def extract_pocket(self, input_protein: str, input_docking_grid: str):
        """Extract pocket atoms and coordinates from protein."""
        try:
            pmol = PandasPdb().read_pdb(input_protein)
        except:
            with open('failed_pocket.txt', 'a') as f:
                f.write(' '.join(input_protein)+'\n')
            return None
        if not os.path.exists(input_docking_grid):
            calculated_docking_grid_sdf(ligand_path=input_docking_grid.replace('.json', '.sdf'))
        with open(input_docking_grid, "r") as file:
            box_dict = json.load(file)

        pdf = pmol.df['ATOM']
        patoms, pcoords, residues = self.find_residues_in_pocket(box_dict, pdf)
        def _filter_pocketatoms(atom):
            if atom[:2] in ['Cd', 'Cs', 'Cn', 'Ce', 'Cm', 'Cf', 'Cl', 'Ca', 'Cr', 'Co', 'Cu', 'Nh', 'Nd', 'Np', 'No', 'Ne', 'Na', 'Ni', 'Nb',
                            'Os', 'Og', 'Hf', 'Hg', 'Hs', 'Ho', 'He', 'Sr', 'Sn', 'Sb', 'Sg', 'Sm', 'Si', 'Sc', 'Se']:
                return None
            if atom[0] >= '0' and atom[0] <= '9':
                return _filter_pocketatoms(atom[1:])
            if atom[0] in ['Z', 'M', 'P', 'D', 'F', 'K', 'I', 'B']:
                return None
            if atom[0] in self.allow_pocket_atoms:
                return atom
            return atom

        atoms, index, residues_tmp = [], [], []
        for i, a in enumerate(patoms):
            output = _filter_pocketatoms(a)
            if output is not None:
                index.append(True)
                atoms.append(output)
                residues_tmp.append(residues[i])
            else:
                index.append(False)

        coordinates = pcoords[index].astype(np.float32)
        residues = residues_tmp
        patoms = atoms
        pcoords = coordinates
        side = [0 if a in self.main_atoms else 1 for a in patoms]

        return patoms, pcoords, residues, side, box_dict


class LigandProcessor:
    """Generate and process ligand conformations."""

    def __init__(self, conf_size: int = 10, seed: int = 42):
        self.conf_size = conf_size
        self.seed = seed

    def smiles_to_mol(self, smiles: str):
        """Convert SMILES to RDKit molecule."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        return mol

    def sdf_to_mol(self, sdf: str):
        """Convert SDF to RDKit molecule."""
        supp = Chem.SDMolSupplier(sdf)
        mol = [mol for mol in supp if mol][0]
        mol = Chem.AddHs(mol)
        return mol

    def generate_conformations(self, mol, num_confs: int = None, use_mmff: bool = True):
        """Generate multiple conformations for a molecule."""
        if num_confs is None:
            num_confs = self.conf_size

        mol = Chem.AddHs(mol) if mol.GetNumAtoms() == mol.GetNumHeavyAtoms() else mol

        try:
            AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, randomSeed=self.seed, clearConfs=True)

            if use_mmff:
                for i in range(len(mol.GetConformers())):
                    try:
                        AllChem.MMFFOptimizeMolecule(mol, confId=i)
                    except:
                        continue
        except:
            return None

        # Align conformations
        noHsIds = [mol.GetAtoms()[i].GetIdx()
                   for i in range(len(mol.GetAtoms()))
                   if mol.GetAtoms()[i].GetAtomicNum() != 1]

        if len(noHsIds) > 0 and len(mol.GetConformers()) > 0:
            try:
                AlignMolConformers(mol, atomIds=noHsIds)
            except:
                pass

        return mol

    def extract_conformations(self, mol) -> List[np.ndarray]:
        """Extract coordinate arrays from molecule conformations."""
        coords_list = []
        for i in range(min(len(mol.GetConformers()), self.conf_size)):
            coords = mol.GetConformers()[i].GetPositions().astype(np.float32)
            coords_list.append(coords)

        # Pad if we have fewer conformations than requested
        while len(coords_list) < self.conf_size:
            if coords_list:
                coords_list.append(coords_list[0].copy())
            else:
                return None

        return coords_list[:self.conf_size]


def process_single_ligand(args_tuple):
    """
    Process a single ligand (for multiprocessing).
    Returns:
        Dict with ligand data or None if failed
    """
    idx, row, conf_size, seed = args_tuple
    processor = LigandProcessor(conf_size=conf_size, seed=seed)

    try:
        if 'SMILES' in row:
            smiles = row['SMILES']
            mol = processor.smiles_to_mol(smiles)
        elif 'sdf_path' in row:
            mol = processor.sdf_to_mol(row['sdf_path'])
            smiles = Chem.MolToSmiles(mol)
        else:
            raise KeyError("'SMILES' or 'sdf_path' not found in DataFrame.")
        identifier = row['Identifier']
        if mol is None:
            return None

        mol = processor.generate_conformations(mol, num_confs=conf_size * 10)
        if mol is None or len(mol.GetConformers()) == 0:
            return None

        coords_list = processor.extract_conformations(mol)
        if coords_list is None:
            return None

        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]

        return {
            'identifier': identifier,
            'smiles': smiles,
            'atoms': atoms,
            'coordinates': coords_list,
            'mol': Chem.RemoveHs(mol),
        }
    except Exception as e:
        return None


def prepare_data_from_df(df_ligands, data_dict, output_path, conf_size, seed=42, num_workers=16):
    if num_workers is None:
        num_workers = cpu_count()

    # Step 3: Generate conformations using multiprocessing
    print(f"\nGenerating ligand conformations (using {num_workers} workers)...")

    # Prepare arguments for multiprocessing
    args_list = [(idx, row, conf_size, seed) for idx, row in df_ligands.iterrows()]

    ligand_data = []
    failed_count = 0

    results = []
    with Pool(processes=num_workers) as pool:
        async_results = [
            pool.apply_async(process_single_ligand, (args,))
            for args in args_list
        ]
        for r in tqdm(async_results, desc="Processing ligands"):
            try:
                results.append(r.get(timeout=30))
            except TimeoutError as e:
                pass # or custom handling

    for result in results:
        if result is not None:
            ligand_data.append(result)
        else:
            failed_count += 1

    print(f"  Successfully processed: {len(ligand_data)} ligands")
    print(f"  Failed: {failed_count} ligands")

    if len(ligand_data) == 0:
        raise ValueError("ERROR: No valid ligands to process!")

    data_dict['ligand_data'] = ligand_data

    # Save to file
    print(f"\nSaving prepared data to: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Print file size
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")

    return output_path


def prepare_data(
    protein_path: str,
    label_ligand_path: str,
    grid_path: str,
    df_ligands: pd.DataFrame,
    output_path: str,
    conf_size: int = 10,
    num_workers: int = None,
    max_ligands: int = None,
    seed: int = 42,
):
    """
    Prepare ligand data for inference (can be run separately).
    Returns:
        Dictionary with prepared data
    """
    print("=" * 80)
    print("Data Preparation for Uni-Mol Docking v2 Screening")
    print("=" * 80)

    # Step 1: Process protein pocket
    print("\nProcessing protein pocket...")
    protein_processor = ProteinProcessor()
    pocket_atoms, pocket_coords, residues, side, box_dict = protein_processor.extract_pocket(
        protein_path, grid_path
    )
    print(f"  Extracted {len(pocket_atoms)} pocket atoms")

    if max_ligands is not None:
        df_ligands = df_ligands.sample(frac=1, random_state=seed)
        df_ligands = df_ligands.head(max_ligands)
        print(f"  Limited to {max_ligands} ligands for testing")

    # Prepare output data structure
    data_dict = {
        'pocket_atoms': pocket_atoms,
        'pocket_coords': pocket_coords,
        'residues': residues,
        'side': side,
        'box_dict': box_dict,
        'conf_size': conf_size,
        'protein_path': protein_path,
        'label_ligand_path': label_ligand_path,
        'grid_path': grid_path,
    }

    prepare_data_from_df(df_ligands, data_dict, output_path, conf_size, seed=seed, num_workers=num_workers)

    print("\n" + "=" * 80)
    print("Data preparation completed successfully!")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(
        description='Uni-Mol Docking v2 Inference Data preparation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--protein', type=str, default="./dataset/6LOX/6LOX.pdb",
                       help='Path to protein PDB file')
    parser.add_argument('--label-ligand', type=str, default="./dataset/6LOX/6LOX_lig.sdf",
                       help='Path to label ligand file')
    parser.add_argument('--grid', type=str, default="./dataset/6LOX/6LOX_lig.json",
                       help='Path to docking grid JSON file')
    parser.add_argument('--ligands', type=str, default="./dataset/PubChemLite_CCSbase_20250905.csv",
                       help='Path to PubChemLite CSV file')
    parser.add_argument('--prepared-data', type=str, default="./dataset/screening_ligands/PubChemLite_processed.pkl",
                       help='Path to prepared data file (.pkl)')
    parser.add_argument('--conf-size', type=int, default=5,
                       help='Number of conformations per ligand')
    parser.add_argument('--chunk-size', type=int, default=None,
                       help='Number of samples per data file')
    parser.add_argument('--num-workers', type=int, default=16,
                       help='Number of parallel workers for data preparation (default: CPU count)')
    parser.add_argument('--max-ligands', type=int, default=None,
                       help='Maximum number of ligands to process (for testing)')

    args = parser.parse_args()

    # Step 2: Load ligands
    print("\nLoading ligands...")
    df_ligands = pd.read_csv(args.ligands)
    print(f"  Total ligands in CSV: {len(df_ligands)}")

    dir_dir = os.path.dirname(args.prepared_data)
    os.makedirs(dir_dir, exist_ok=True)

    if args.chunk_size is None or (args.max_ligands is not None and args.chunk_size > args.max_ligands):
        prepare_data(
            protein_path=args.protein,
            label_ligand_path=args.label_ligand,
            grid_path=args.grid,
            df_ligands=df_ligands,
            output_path=args.prepared_data,
            conf_size=args.conf_size,
            num_workers=args.num_workers,
            max_ligands=args.max_ligands,
        )
    else:
        num_rows = len(df_ligands)
        base_name = os.path.basename(args.prepared_data)
        tokens = base_name.split('.')
        for i in range(0, num_rows, args.chunk_size):
            output_path = os.path.join(dir_dir, f'{tokens[0]}_{i:02d}.{tokens[1]}')
            if os.path.isfile(output_path):
                continue
            print(f" Processing sample {i}/{num_rows}")
            chunk = df_ligands.iloc[i:i + args.chunk_size]
            prepare_data(
                protein_path=args.protein,
                label_ligand_path=args.label_ligand,
                grid_path=args.grid,
                df_ligands=chunk,
                output_path=output_path,
                conf_size=args.conf_size,
                num_workers=args.num_workers,
                max_ligands=args.max_ligands,
            )
            # chunk.to_csv(output_path.replace('.pkl', '.csv'), index=False)


if __name__ == '__main__':
    main()