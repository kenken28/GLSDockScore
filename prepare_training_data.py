import os
import sys
import pickle
import lmdb
import pandas as pd
import random
from tqdm import tqdm
import argparse
import math
import shutil
from pathlib import Path
from typing import Callable

sys.path.append('./Uni-Mol/unimol_docking_v2')
from interface.predictor import Processor


class LMDBDatasetManager:
    """
    A class for managing LMDB datasets with CRUD operations.
    Opens the dataset with all keys preloaded for efficient access.
    """
    def __init__(self, lmdb_path, readonly=False, map_size=int(100e9)):
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.map_size = map_size
        self.env = None
        self.keys = []
        self._open_database()
        self._load_keys()
        # Initialize processor for data generation
        self.processor = Processor(mode='single', nthreads=1, conf_size=10)

    def _open_database(self):
        """Open the LMDB database."""
        self.env = lmdb.open(
            self.lmdb_path,
            subdir=False,
            readonly=self.readonly,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
            map_size=self.map_size,
        )

    def _load_keys(self):
        """Preload all keys from the database."""
        with self.env.begin() as txn:
            self.keys = [key.decode('ascii') for key in txn.cursor().iternext(values=False)]

    def get_dataframe(self):
        rows = []
        for key in self.keys:
            rows.append(self.get_row(key))
        return pd.DataFrame(rows)

    def get_row(self, key_or_index):
        """
        Get a row from the dataset by key or index.
        Args:
            key_or_index: Either a string key or an integer index
        Returns:
            Dictionary containing the data for the row
        """
        key = str(key_or_index)
        if key not in self.keys:
            raise KeyError(f"Key '{key}' not found in database")

        with self.env.begin() as txn:
            data_pickled = txn.get(key.encode('ascii'))
            if data_pickled is None:
                raise KeyError(f"Key '{key}' not found in database")
            return pickle.loads(data_pickled)

    def add_column(self, column_name, source_column, transform):
        """
        Add a new column to all rows in the dataset.
        The values are computed based on an existing column using a transform function.

        Args:
            column_name: Name of the new column to add
            source_column: Name of the existing column to base values on
            transform_func: Function that takes the source column value and returns the new value

        Returns:
            Number of rows updated
        """
        if self.readonly:
            raise RuntimeError("Cannot add column in readonly mode")

        count = 0
        with self.env.begin(write=True) as txn:
            for key in tqdm(self.keys, desc=f"Adding column '{column_name}'"):
                # Get current data
                data_pickled = txn.get(key.encode('ascii'))
                if data_pickled is None:
                    continue

                data = pickle.loads(data_pickled)

                # Check if source column exists
                if source_column not in data:
                    raise KeyError(f"Source column '{source_column}' not found in row with key '{key}'")

                # Compute new value
                source_value = data[source_column]
                if isinstance(transform, Callable):
                    new_value = transform(source_value)
                else:
                    new_value = transform[source_value]

                # Add new column
                data[column_name] = new_value

                # Write back
                txn.put(key.encode('ascii'), pickle.dumps(data, protocol=-1))
                count += 1

        return count

    def __len__(self):
        """Return the number of entries in the database."""
        return len(self.keys)

    def __getitem__(self, key_or_index):
        """Allow dictionary-like access."""
        return self.get_row(key_or_index)

    def __repr__(self):
        return f"LMDBDatasetManager(path='{self.lmdb_path}', entries={len(self.keys)}, readonly={self.readonly})"

    def close(self):
        """Close the database connection."""
        if self.env is not None:
            self.env.close()
            self.env = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def training_map_size(count):
    # Windows reserves the entire writable mapping on disk, even for a tiny split.
    return max(64, count) * 1024**2 if os.name == "nt" else int(10e9)


def write_dicts_to_lmdb(dicts, lmdb_save_path):
    env_new = lmdb.open(
        lmdb_save_path,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=training_map_size(len(dicts)),
    )
    txn_write = env_new.begin(write=True)
    txn_write.drop(env_new.open_db(None, txn=txn_write), delete=False)
    for i, row in tqdm(enumerate(dicts), total=len(dicts)):
        pickled_row = pickle.dumps(row, protocol=-1)
        txn_write.put(f"{i}".encode("ascii"), pickled_row)
    txn_write.commit()
    env_new.close()


def split_records(records, scores, seed):
    """Attach each pose's own score and keep identical SMILES in the same split."""
    by_file = scores.set_index("sdf_filename", verify_integrity=True)["r_i_docking_score"]
    if not all(math.isfinite(value) for value in by_file):
        raise ValueError("docked_results.csv contains missing or non-finite scores")
    if sorted(row["sdf_filename"] for row in records) != sorted(by_file.index):
        raise ValueError("Prepared SDF files do not match docked_results.csv. Check preprocessing failures.")

    groups = sorted({row["smi"] for row in records})
    if len(groups) < 2:
        raise ValueError("At least two distinct molecules are needed for training and validation")
    random.Random(seed).shuffle(groups)
    valid = set(groups[:max(1, len(groups) // 10)])
    train_rows, valid_rows = [], []
    for row in records:
        label = -float(by_file[row["sdf_filename"]])
        target = valid_rows if row["smi"] in valid else train_rows
        target.append(dict(row, score=label))
    return train_rows, valid_rows


def main():
    parser = argparse.ArgumentParser(description="Prepare training and validation LMDBs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Use 12 inputs in a separate directory")
    args = parser.parse_args()
    root = Path("dataset")
    source = root / "training_ligands"
    output = root / "smoke" if args.smoke else root
    proteins, grids = sorted(source.glob("*.pdb")), sorted(source.glob("*.json"))
    if len(proteins) != 1 or len(grids) != 1:
        parser.error(f"Expected one PDB and one JSON grid in {source}")
    scores = pd.read_csv(source / "docked_results.csv")
    if not {"sdf_filename", "r_i_docking_score"}.issubset(scores):
        parser.error("docked_results.csv requires sdf_filename and r_i_docking_score")
    scores = scores.sort_values("sdf_filename")
    if args.smoke:
        scores = scores.head(12)
    files = []
    for filename in scores.sdf_filename:
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".sdf"):
            parser.error(f"Invalid SDF filename: {filename}")
        path = source / filename
        if not path.is_file():
            parser.error(f"Missing {path}")
        files.append(str(path))
    if not files or not scores.sdf_filename.is_unique:
        parser.error("Expected a non-empty list of unique SDF filenames")

    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        for name in ("dict_mol.txt", "dict_pkt.txt"):
            shutil.copyfile(root / name, output / name)

    processor = Processor.build_processors("batch_one2many", nthreads=8, conf_size=10, cluster=True)
    processor.lmdb_map_size = training_map_size(len(files))
    db = processor.preprocess(str(proteins[0]), files, [str(grids[0])] * len(files), "", str(output))
    with LMDBDatasetManager(str(output / f"{db}.lmdb"), readonly=True) as dataset:
        records = [dataset[i] for i in range(len(dataset))]
    train, valid = split_records(records, scores, args.seed)
    for split, rows in (("train", train), ("valid", valid)):
        write_dicts_to_lmdb(rows, str(output / f"{split}.lmdb"))
        print(f"{split}: {len(rows)} records")


if __name__ == "__main__":
    main()
