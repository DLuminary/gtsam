"""
GTSAM Copyright 2010-2026, Georgia Tech Research Corporation,
Atlanta, Georgia 30332-0415
All Rights Reserved

See LICENSE for the license information

Unit tests for the Doppler factors that depend on the receiver position.
Author: DLuminary
"""
import pickle
import unittest

import numpy as np
from gtsam.symbol_shorthand import D, O, P, T, V, X
from gtsam.utils.test_case import GtsamTestCase

import gtsam
from gtsam import gnss

SITE = (33.7, -84.4, 300.0)
ORIGIN = gnss.ecefFromLla(*SITE)
FRAME = gtsam.Pose3(gnss.enuRotationFromEcef(*SITE[:2]).inverse(), ORIGIN)

# Local east, north, up coordinates of four satellites and a tower.
POSITIONS = np.array([[-300., 400., 560.], [600., 100., 570.],
                      [200., -800., 590.], [-700., -500., 580.],
                      [18., 4., .2]]) * 1e3
VELOCITIES = np.array([[6800., 2400., 40.], [-6700., 4200., 0.],
                       [5200., -5000., 20.], [1000., 7400., -30.],
                       [0., 0., 0.]])
ORBIT_ERROR = np.array([900., -20., 60., -70., 80., 110.])

# The rate correction and orbit corrections of each transmitter.
KEYS = [[], [T(1)], [T(2), O(2)], [T(3), O(3)], [T(2)]]


def transmitter(i):
    """Transmitter i in Earth-centered, Earth-fixed coordinates."""
    return gnss.TransmitterRangeRate(FRAME.transformFrom(POSITIONS[i]),
                                     FRAME.rotation().rotate(VELOCITIES[i]),
                                     1e-9 * i)


def make_factors(robust=None):
    """Create every factor with observations of all transmitters."""
    arm = gnss.LeverArm(np.array([0.3, -0.1, 1.2]), np.array([0.1, 0., 0.4]))
    factors = [
        gtsam.DopplerPositionFactor(X(0), V(0), D(0), FRAME, robust),
        gtsam.DopplerPositionFactorArm(P(0), V(0), D(0), arm, FRAME, robust),
        gtsam.SingleDifferenceDopplerPositionFactor(X(0), V(0), FRAME, robust),
        gtsam.SingleDifferenceDopplerPositionFactorArm(P(0), V(0), arm, FRAME,
                                                       robust)
    ]
    for factor in factors:
        for i, keys in enumerate(KEYS):
            model = transmitter(i)
            if len(keys) == 2:
                model = model.withOrbitCorrections(120.)
            factor.add(*keys, model, 10. * i, 0.5)
    return factors


def make_values():
    """Values for every variable used by make_factors."""
    values = gtsam.Values()
    pose = gtsam.Pose3(gtsam.Rot3.RzRyRx(0.1, -0.2, 0.7),
                       np.array([40., -25., 12.]))
    values.insert(P(0), pose)
    values.insert(X(0), pose.translation())
    values.insert(V(0), np.array([21., -13., 2.]))
    for key, value in ((D(0), -4e-9), (T(1), 90.), (T(2), -60.), (T(3), 15.)):
        values.insert(key, value)
    values.insert(O(2), ORBIT_ERROR)
    values.insert(O(3), -0.5 * ORBIT_ERROR)
    return values


class TestDopplerPositionFactor(GtsamTestCase):
    """Exercise the Doppler position factors through the wrapper."""

    def test_predictions(self):
        """Compare residuals with the range rate, clocks and corrections."""
        values = make_values()
        position = FRAME.transformFrom(values.atPoint3(X(0)))
        velocity = FRAME.rotation().rotate(values.atPoint3(V(0)))
        for i in range(4):
            model = transmitter(i).withOrbitCorrections(90.)
            factor = gtsam.DopplerPositionFactor(X(0), V(0), D(0), FRAME)
            factor.add(T(1), O(2), model, 100.)
            state = np.append(model.position, model.velocity)
            state += model.partials @ values.atVector(O(2))
            drift = values.atDouble(D(0)) - model.clockDrift
            expected = (gnss.geometricRangeRate(state[:3], state[3:], position,
                                                velocity) +
                        gnss.C_LIGHT * drift - values.atDouble(T(1)) - 100.)
            np.testing.assert_allclose(factor.unwhitenedError(values), expected,
                                       atol=1e-6)

    def test_jacobians(self):
        """Compare every linearization with a central difference."""
        values = make_values()
        steps = {"d": 1e-9}  # The receiver clock drift is in s/s.
        sizes = {"p": 6, "x": 3, "v": 3, "o": 6}
        rng = np.random.default_rng(1)
        for factor in make_factors():
            with self.subTest(type(factor).__name__):
                ahead, behind = gtsam.VectorValues(), gtsam.VectorValues()
                zero = gtsam.VectorValues()
                for key in factor.keys():
                    name = chr(gtsam.symbolChr(key))
                    step = steps.get(name, 1e-3) * rng.normal(
                        size=sizes.get(name, 1))
                    ahead.insert(key, step)
                    behind.insert(key, -step)
                    zero.insert(key, 0. * step)
                expected = factor.noiseModel().whiten(
                    (factor.unwhitenedError(values.retract(ahead)) -
                     factor.unwhitenedError(values.retract(behind))) / 2)
                linear = factor.linearize(values)
                actual = linear.error_vector(ahead) - linear.error_vector(zero)
                np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_keys(self):
        """The reported keys of an observation rebuild it."""
        for factor in make_factors():
            with self.subTest(type(factor).__name__):
                self.assertEqual(
                    [factor.observationKeys(i) for i in range(5)], KEYS)
        factor = make_factors()[0]
        rebuilt = gtsam.DopplerPositionFactor(X(0), V(0), D(0), FRAME)
        epoch = factor.epoch()
        for i in range(epoch.size()):
            rebuilt.add(*factor.observationKeys(i), epoch.model(i),
                        epoch.measured(i), epoch.sigma(i))
        self.gtsamAssertEquals(rebuilt, factor)

    def test_mistakes(self):
        """Report wrong corrections and satellites without a finite state."""
        values = make_values()
        values.update(O(2), np.zeros(3))
        factor = make_factors()[0]
        with self.assertRaises(RuntimeError):
            factor.unwhitenedError(values)
        with self.assertRaises(ValueError):  # No withOrbitCorrections().
            factor.add(T(1), O(1), transmitter(1), 0.)
        with self.assertRaises(ValueError):  # A tower has no orbit.
            transmitter(4).withOrbitCorrections(0.)
        with self.assertRaises(ValueError):
            gnss.TransmitterRangeRate(np.full(3, np.nan), np.zeros(3))

    def test_pickle(self):
        """Preserve every factor, with and without a robust estimator."""
        estimator = gtsam.noiseModel.mEstimator
        scalar = estimator.Base.ReweightScheme.Scalar
        for robust in (None, estimator.Huber.Create(1.345, scalar)):
            for factor in make_factors(robust):
                with self.subTest(type(factor).__name__, robust=bool(robust)):
                    copy = pickle.loads(pickle.dumps(factor))
                    self.gtsamAssertEquals(copy, factor)

    def test_locate_moving_receiver(self):
        """Find the position and velocity from towers with known clocks."""
        position = np.array([3100., -5200., 400.])
        velocity = np.array([60., 35., -4.])
        ecef = FRAME.transformFrom(position)
        ecef_velocity = FRAME.rotation().rotate(velocity)
        factor = gtsam.SingleDifferenceDopplerPositionFactor(X(0), V(0), FRAME)
        rng = np.random.default_rng(3)
        for east, north in rng.uniform(-9e3, 9e3, (12, 2)):
            tower = gnss.TransmitterRangeRate(
                FRAME.transformFrom(np.array([east, north, rng.uniform(0, 900)
                                              ])))
            rate = gnss.geometricRangeRate(tower.position, np.zeros(3), ecef,
                                           ecef_velocity)
            # The unknown drift of the receiver cancels.
            factor.add(tower, rate + 250., 0.1)
        graph = gtsam.NonlinearFactorGraph()
        graph.add(factor)
        initial = gtsam.Values()
        initial.insert(X(0), position + np.array([400., -300., 200.]))
        initial.insert(V(0), np.array([50., 30., 0.]))
        result = gtsam.LevenbergMarquardtOptimizer(graph, initial).optimize()
        np.testing.assert_allclose(result.atPoint3(X(0)), position, atol=1e-2)
        np.testing.assert_allclose(result.atPoint3(V(0)), velocity, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
