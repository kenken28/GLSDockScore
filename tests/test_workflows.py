import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import inference_data_prep as prep
import inference_screening as screening
import prepare_training_data as training

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_missing_inputs_fail_both_launchers(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp, "scripts")
            scripts.mkdir()
            for name in ("train.sh", "screen.sh"):
                with self.subTest(name=name):
                    script = scripts / name
                    script.write_bytes((ROOT / "scripts" / name).read_bytes())
                    result = subprocess.run([shutil.which("bash"), script.as_posix()], cwd=tmp,
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Missing", result.stderr)

    def test_limit_applies_once_before_chunking(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp, "input.csv")
            pd.DataFrame({"Identifier": range(7), "SMILES": ["C"] * 7}).to_csv(csv, index=False)
            argv = ["prep", "--ligands", str(csv), "--prepared-data", str(Path(tmp, "part.pkl")),
                    "--chunk-size", "2", "--max-ligands", "3"]
            with patch.object(sys, "argv", argv), patch.object(prep, "prepare_data") as run:
                prep.main()
            rows = [c.kwargs["df_ligands"] for c in run.call_args_list]
            self.assertEqual([len(chunk) for chunk in rows], [2, 1])
            self.assertEqual(pd.concat(rows).Identifier.nunique(), 3)

    def test_failed_input_is_accounted_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp, "part.pkl")
            df = pd.DataFrame({"Identifier": ["ok", "bad"], "SMILES": ["C", ""]})
            with patch.object(prep, "Pool") as pool:
                good, bad = unittest.mock.Mock(), unittest.mock.Mock()
                good.get.return_value = {"identifier": "ok"}
                bad.get.side_effect = prep.TimeoutError()
                pool.return_value.__enter__.return_value.apply_async.side_effect = [good, bad]
                prep.prepare_data_from_df(df, {}, output, conf_size=1, num_workers=1)
            failed = pd.read_csv(output.with_suffix(".failed.csv"))
            self.assertEqual(failed.to_dict("records"), [{"Identifier": "bad", "reason": "worker timeout"}])

    def test_matching_scores_and_disjoint_split(self):
        df = pd.DataFrame({"sdf_filename": ["a.sdf", "b.sdf", "c.sdf"],
                           "r_i_docking_score": [-2.0, -4.0, -6.0]})
        rows = [{"smi": smi, "sdf_filename": filename}
                for smi, filename in zip(["same", "same", "other"], df.sdf_filename)]
        train, valid = training.split_records(rows, df, seed=42)
        self.assertTrue(train and valid)
        self.assertFalse({r["smi"] for r in train} & {r["smi"] for r in valid})
        self.assertEqual({r["sdf_filename"]: r["score"] for r in train + valid},
                         {"a.sdf": 2.0, "b.sdf": 4.0, "c.sdf": 6.0})

    def test_rebuild_does_not_leave_old_lmdb_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp, "train.lmdb"))
            training.write_dicts_to_lmdb([{"i": 1}, {"i": 2}], db)
            training.write_dicts_to_lmdb([{"i": 3}], db)
            if os.name == "nt":
                self.assertLess(Path(db).stat().st_size, 128 * 1024**2)
            with training.LMDBDatasetManager(db, readonly=True) as dataset:
                self.assertEqual(len(dataset), 1)
                self.assertEqual(dataset[0]["i"], 3)

    def test_inference_retries_existing_output_and_ignores_unrelated_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp, "prepared"), Path(tmp, "outputs")
            inp.mkdir()
            (inp / "PubChemLite_test.pkl").touch()
            (out / "PubChemLite_test").mkdir(parents=True)
            (out / "old").mkdir()
            pd.DataFrame({"identifier": ["old"], "score_mean": [10]}).to_csv(
                out / "old" / "screening_results.csv", index=False)

            def write_result(**kw):
                path = Path(kw["output_dir"]) / "screening_results.csv"
                pd.DataFrame({"identifier": ["new"], "score_mean": [5]}).to_csv(path, index=False)
                return path

            argv = ["screen", "--prepared-data", str(inp), "--output", str(out), "--device", "cpu"]
            with patch.object(sys, "argv", argv), patch.object(
                    screening, "run_inference_from_prepared", side_effect=write_result):
                screening.main()
            combined = pd.read_csv(out / "screening_results_combined.csv")
            self.assertEqual(combined.identifier.tolist(), ["new"])
            self.assertNotIn("Unnamed: 0", combined.columns)


if __name__ == "__main__":
    unittest.main()
