import unittest

import numpy as np

from src.skfallback import (
    LogisticRegression,
    StandardScaler,
    average_precision_score,
    cross_val_predict,
    make_pipeline,
    roc_auc_score,
    roc_curve,
)


class BinaryMetricsTests(unittest.TestCase):
    def test_auc_and_average_precision_with_tied_scores(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.4, 0.35, 0.8])
        self.assertAlmostEqual(roc_auc_score(y, scores), 0.75)
        self.assertAlmostEqual(average_precision_score(y, scores), 5 / 6)

    def test_roc_curve_includes_origin_and_infinite_threshold(self):
        fpr, tpr, thresholds = roc_curve([0, 1], [0.2, 0.8])
        np.testing.assert_array_equal(fpr, [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(tpr, [0.0, 1.0, 1.0])
        self.assertTrue(np.isinf(thresholds[0]))


class LogisticRegressionTests(unittest.TestCase):
    def test_standardized_model_separates_and_cross_validation_predicts(self):
        X = np.array([[0.0], [1.0], [2.0], [8.0], [9.0], [10.0]])
        y = np.array([0, 0, 0, 1, 1, 1])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (6, 2))
        self.assertTrue(np.all(probabilities[:3, 1] < 0.5))
        self.assertTrue(np.all(probabilities[3:, 1] > 0.5))

        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        cv = cross_val_predict(estimator, X, y, cv=3, method="predict_proba")
        self.assertEqual(cv.shape, (6, 2))
        self.assertTrue(np.isfinite(cv).all())
        self.assertTrue(np.allclose(cv.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
