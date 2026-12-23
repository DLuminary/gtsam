"""
GTSAM Copyright 2010-2019, Georgia Tech Research Corporation,
Atlanta, Georgia 30332-0415
All Rights Reserved

See LICENSE for the license information

GNSS factors with shared receiver biases.
"""
import unittest

import numpy as np

import gtsam
from gtsam.utils.test_case import GtsamTestCase

RECEIVER = np.array([-3813000.0, 3554000.0, 3662000.0])
X, BIASES = 0, [2, 3, 4]
# Inter-system biases of Galileo and GLONASS, and the GLONASS
# inter-frequency bias, whose coefficient is the frequency channel.
TRUTH = [-7.4, 11.2, 0.83]
SATELLITES = [
    ([-0.9, 0.3, 0.4], [0, 0, 0]), ([-0.2, 0.9, 0.5], [0, 0, 0]),
    ([-0.6, 0.1, 0.8], [1, 0, 0]), ([-0.3, 0.6, 0.9], [1, 0, 0]),
    ([-0.95, 0.6, 0.1], [0, 1, 3]), ([-0.1, 0.4, 0.9], [0, 1, 5]),
    ([-0.7, 0.7, 0.2], [0, 1, -4]), ([-0.5, 0.2, 0.7], [0, 1, -7]),
]


def position(direction):
    """Place a satellite in the given direction."""
    return RECEIVER + 2.2e7 * np.array(direction) / np.linalg.norm(direction)


def measure(satellite, coefficients):
    """The range that a plain factor predicts, plus the biases."""
    factor = gtsam.PseudorangeFactor(X, 1)
    factor.add(gtsam.gnss.Pseudorange(satellite), 0.0)
    truth = gtsam.Values()
    truth.insertPoint3(X, RECEIVER)
    truth.insertDouble(1, 1e-7)
    return factor.unwhitenedError(truth)[0] + np.dot(coefficients, TRUTH)


class TestGnssBiases(GtsamTestCase):
    """Test biased factors on epochs of three systems."""

    def test_epochs_with_different_systems(self):
        """The same class serves epochs with no, one or three biases."""
        graph = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()
        initial.insertPoint3(X, RECEIVER + np.array([30.0, -20.0, 10.0]))
        for key in BIASES:
            initial.insertDouble(key, 0.0)
        for count, used in ((0, 2), (1, 4), (3, 8)):
            clock = 10 + count
            initial.insertDouble(clock, 0.0)
            factor = gtsam.BiasedPseudorangeFactor(X, clock, BIASES[:count])
            for direction, coefficients in SATELLITES[:used]:
                satellite = position(direction)
                factor.add(gtsam.gnss.Pseudorange(satellite),
                           measure(satellite, coefficients), 1.0,
                           coefficients[:count])
            self.assertEqual(factor.size(), 2 + count)
            graph.add(factor)
        result = gtsam.LevenbergMarquardtOptimizer(graph, initial).optimize()
        np.testing.assert_allclose(result.atPoint3(X), RECEIVER, atol=1e-4)
        biases = [result.atDouble(key) for key in BIASES]
        np.testing.assert_allclose(biases, TRUTH, atol=1e-4)

    def test_interface(self):
        """add() takes the plain model, and plain lists as coefficients."""
        model = gtsam.gnss.Pseudorange(position([-0.1, 0.4, 0.9]))
        huber = gtsam.noiseModel.mEstimator.Huber.Create(1.345)
        factor = gtsam.BiasedPseudorangeFactor(X, 1, BIASES, huber)
        factor.add(model, 2.2e7)
        factor.add(model, 2.2e7, 0.5, [0, 1, -4])
        factor.add(model, 2.2e7, coefficients=np.array([1.0, 0.0, 0.0]))
        self.assertEqual(factor.epoch().size(), 3)
        self.assertEqual(factor.epoch().sigma(1), 0.5)
        self.assertIsNotNone(factor.robust())
        with self.assertRaises(ValueError):
            factor.add(model, 2.2e7, 0.5, [0, 1])
        self.assertEqual(factor.dim(), 3)
        difference = gtsam.BiasedDoubleDifferencePseudorangeFactor(X, BIASES)
        self.assertEqual(difference.clockElimination(),
                         gtsam.ClockElimination.DoubleDifference)


if __name__ == "__main__":
    unittest.main()
