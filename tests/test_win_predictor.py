import unittest
from unittest.mock import patch

from src.models.win_predictor import ABEWinPredictor


class WinPredictorCompatibilityTests(unittest.TestCase):
    def test_uses_modern_l2_parameters_when_alpha_is_available(self):
        with patch("src.models.win_predictor.inspect.signature") as signature, patch(
            "src.models.win_predictor.LogisticRegression"
        ) as logistic_regression:
            signature.return_value.parameters = {"alpha": object()}

            ABEWinPredictor()

        logistic_regression.assert_called_once_with(
            alpha=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=200,
        )


if __name__ == "__main__":
    unittest.main()
