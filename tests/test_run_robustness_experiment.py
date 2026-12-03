import unittest

from scripts.run_robustness_experiment import build_run_specs, generate_seeds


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


if __name__ == "__main__":
    unittest.main()
