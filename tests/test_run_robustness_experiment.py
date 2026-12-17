import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run_robustness_experiment import (
    _copy_initial_annotations,
    build_run_specs,
    generate_seeds,
)


class RobustnessExperimentTests(unittest.TestCase):
    def test_master_seed_sampling_is_reproducible_and_unique(self) -> None:
        first = generate_seeds(runs=5, master_seed=20261203, explicit_seeds=None)
        second = generate_seeds(runs=5, master_seed=20261203, explicit_seeds=None)

        self.assertEqual(first, second)
        self.assertEqual(len(first), len(set(first)))

    def test_explicit_seed_list_is_preserved(self) -> None:
        self.assertEqual(
            generate_seeds(
                runs=None,
                master_seed=None,
                explicit_seeds=[0, 3, 7],
            ),
            [0, 3, 7],
        )

    def test_gpu_assignment_is_round_robin(self) -> None:
        specs = build_run_specs([1, 2, 3], ["0", "1"])

        self.assertEqual([(spec.run_id, spec.gpu) for spec in specs], [
            ("seed-1", "0"),
            ("seed-2", "1"),
            ("seed-3", "0"),
        ])

    def test_duplicate_explicit_seeds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_seeds(runs=None, master_seed=None, explicit_seeds=[2, 2])

    def test_isolated_run_copies_all_registered_reference_annotations(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "dataset" / "annotations"
            source.mkdir(parents=True)
            for filename in (
                "train_initial.json",
                "val_truegt.json",
                "test_truegt_clipped.json",
            ):
                (source / filename).write_text("{}\n")

            initial = _copy_initial_annotations(root / "dataset", root / "run")

            self.assertEqual(initial.name, "train_initial.json")
            self.assertEqual(
                sorted(path.name for path in (root / "run" / "annotations").iterdir()),
                ["test_truegt_clipped.json", "train_initial.json", "val_truegt.json"],
            )


if __name__ == "__main__":
    unittest.main()
