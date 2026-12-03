"""Focused leakage and decision-rule checks, without loading TabPFN."""
import unittest
import numpy as np
from run_local_improvements import choose_threshold, choose_preprocessing, augment_context


class SelectionTests(unittest.TestCase):
    def test_threshold_recovers_minority_and_tie_prefers_half(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .2, .3, .4])
        self.assertAlmostEqual(choose_threshold(y, p), .3)
        self.assertAlmostEqual(choose_threshold(y, np.array([0., 0., 1., 1.])), .5)

    def test_preprocessing_uses_validation_only_and_native_on_tie(self):
        y = np.array([0, 1, 0, 1])
        good = np.eye(2)[y]
        bad = np.eye(2)[1-y]
        self.assertEqual(choose_preprocessing(y, {'native': bad, 'median': good, 'indicator': bad}), 'median')
        self.assertEqual(choose_preprocessing(y, {'native': good, 'median': good, 'indicator': good}), 'native')

    def test_augmentation_preserves_observed_values_and_original_missingness(self):
        a = np.arange(200., dtype=float).reshape(20, 10)
        a[0, 0] = np.nan
        original = a.copy()
        low = augment_context(a, .25, 10)
        high = augment_context(a, .5, 10)
        np.testing.assert_array_equal(a, original)
        self.assertTrue(np.isnan(high)[np.isnan(low)].all())
        self.assertTrue(np.isnan(high[0, 0]))
        np.testing.assert_array_equal(high[np.isfinite(high)], a[np.isfinite(high)])
        self.assertGreater(np.isnan(high).sum(), np.isnan(low).sum())


if __name__ == '__main__':
    unittest.main()
