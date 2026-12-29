/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

// testDopplerPositionFactor.cpp
// Test range rates and factors that depend on the receiver position.
// Author: DLuminary

#include <CppUnitLite/TestHarness.h>
#include <gtsam/base/TestableAssertions.h>
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/gnss/DopplerFactor.h>
#include <gtsam/gnss/tests/gnssTestHelpers.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/factorTesting.h>

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gtsam;
using namespace gtsam::gnss_test;
using symbol_shorthand::D;  // receiver clock drift [s/s]
using symbol_shorthand::O;  // transmitter corrections
using symbol_shorthand::P;  // body pose
using symbol_shorthand::T;  // rate correction of a transmitter [m/s]
using symbol_shorthand::V;  // velocity [m/s]
using symbol_shorthand::X;  // receiver position [m]

/* ************************************************************************* */
namespace leo {

constexpr double kGravity = 3.986004418e14;  // m^3/s^2
const Pose3 kNav = tokyo::ecefTnav();
const Point3 kReceiver = kNav.translation();
const Vector3 kVelocity(12.0, -7.0, 3.0);
const Vector3 kEarth(0.0, 0.0, gnss::OMGE);
const Vector6 kOrbitError{900, -20, 60, -70, 80, 110};

// Circular orbit at a height of 550 km in ECEF, overhead at time zero.
Point3 orbit(double time, double heading = 0.6) {
  const double radius = 6921e3;
  const double angle = std::sqrt(kGravity / std::pow(radius, 3)) * time;
  const Vector3 up = kReceiver.normalized();
  const Vector3 track =
      kNav.rotation().rotate(Vector3(std::cos(heading), std::sin(heading), 0));
  const Vector3 along = (track - up * up.dot(track)).normalized();
  return Rot3::Rz(-gnss::OMGE * time) *
         Point3(radius * (std::cos(angle) * up + std::sin(angle) * along));
}

gnss::TransmitterRangeRate satellite(double time, double heading = 0.6) {
  const double step = 0.01;
  return gnss::TransmitterRangeRate(
      orbit(time, heading),
      (orbit(time + step, heading) - orbit(time - step, heading)) /
          (2.0 * step),
      1e-8);
}

// Differentiating a range that solves for the travel time gives the rate,
// which includes the motion of the transmitter during that time.
TEST(GeometricRangeRate, IncludesTravelTime) {
  const auto range = [](double time) {
    double result = 0.0;
    for (int i = 0; i < 6; ++i) {
      result = gnss::geometricRange(orbit(time - result / gnss::C_LIGHT),
                                    kReceiver + kVelocity * time);
    }
    return result;
  };
  const double time = -150.0, step = 0.01;
  const double expected =
      (range(time + step) - range(time - step)) / (2.0 * step);
  const auto model = satellite(time - range(time) / gnss::C_LIGHT);
  const Point3 receiver = kReceiver + kVelocity * time;
  EXPECT_DOUBLES_EQUAL(expected,
                       gnss::geometricRangeRate(model.position, model.velocity,
                                                receiver, kVelocity),
                       1e-5);

  // The rate without the travel time is off by centimeters per second.
  const gnss::RangeRate instantaneous(model.position, model.velocity, receiver);
  EXPECT(std::abs(instantaneous(kVelocity, 0.0) - expected) > 0.05);
}

// Compare all four derivatives of the range rate with numerical ones. Both ends
// move fast, so that the small terms from the rotation of the Earth matter.
TEST(GeometricRangeRate, Jacobians) {
  const std::function<double(const Point3&, const Vector3&, const Point3&,
                             const Vector3&)>
      rate = [](const Point3& sat, const Vector3& satVelocity,
                const Point3& rcv, const Vector3& rcvVelocity) {
        return gnss::geometricRangeRate(sat, satVelocity, rcv, rcvVelocity);
      };
  const Point3 sat = orbit(80.0);
  const Vector3 satVelocity = satellite(80.0).velocity;
  const Vector3 velocity(3000.0, -5000.0, 2000.0);
  Matrix13 H1, H2, H3, H4;
  gnss::geometricRangeRate(sat, satVelocity, kReceiver, velocity, H1, H2, H3,
                           H4);
  const auto check = [&](const Matrix& expected, const Matrix13& actual) {
    return assert_equal(expected, Matrix(actual), 1e-10);
  };
  EXPECT(check(
      numericalDerivative41(rate, sat, satVelocity, kReceiver, velocity, 1.0),
      H1));
  EXPECT(check(
      numericalDerivative42(rate, sat, satVelocity, kReceiver, velocity, 1.0),
      H2));
  EXPECT(check(
      numericalDerivative43(rate, sat, satVelocity, kReceiver, velocity, 1.0),
      H3));
  EXPECT(check(
      numericalDerivative44(rate, sat, satVelocity, kReceiver, velocity, 1.0),
      H4));

  // Coincident positions follow the zero convention of geometricRange.
  EXPECT_DOUBLES_EQUAL(
      0.0,
      gnss::geometricRangeRate(kReceiver, satVelocity, kReceiver, kVelocity, H1,
                               H2, H3, H4),
      1e-12);
  EXPECT(H1.isZero() && H2.isZero() && H3.isZero() && H4.isZero());
}

// Change an orbit at one time and integrate its motion for five minutes. The
// constant corrections must still describe the difference.
TEST(TransmitterRangeRate, OrbitCorrections) {
  const auto derivative = [](const Vector6& state) {
    const Vector3 r = state.head<3>();
    Vector6 result;
    result << state.tail<3>(), -kGravity / std::pow(r.norm(), 3) * r;
    return result;
  };
  // The inertial axes coincide with the ECEF axes at time zero.
  const auto start = satellite(0.0).withOrbitCorrections(0.0);
  Vector6 state;
  state << start.position, start.velocity;
  state += start.partials * kOrbitError;
  state.tail<3>() += kEarth.cross(Vector3(state.head<3>()));
  const double duration = 300.0, step = 0.5;
  for (int i = 0; i < duration / step; ++i) {
    const Vector6 k1 = derivative(state);
    const Vector6 k2 = derivative(state + 0.5 * step * k1);
    const Vector6 k3 = derivative(state + 0.5 * step * k2);
    const Vector6 k4 = derivative(state + step * k3);
    state += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  }
  const Rot3 turn = Rot3::Rz(-gnss::OMGE * duration);
  const Vector3 position = turn * Point3(state.head<3>());
  const Vector3 velocity =
      turn * Point3(state.tail<3>()) - kEarth.cross(position);

  const auto known = satellite(duration).withOrbitCorrections(duration);
  const Vector6 change = known.partials * kOrbitError;
  EXPECT(assert_equal(Vector3(position - known.position),
                      Vector3(change.head<3>()), 0.1));
  EXPECT(assert_equal(Vector3(velocity - known.velocity),
                      Vector3(change.tail<3>()), 3e-4));
  EXPECT(change.head<3>().norm() > 500.0);
}

// A satellite whose orbit could not be computed has no finite state.
TEST(TransmitterRangeRate, RejectsInvalidStates) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const gnss::TransmitterRangeRate model = satellite(0.0);
  CHECK_EXCEPTION(gnss::TransmitterRangeRate(Point3(nan, 0.0, 0.0)),
                  std::invalid_argument);
  CHECK_EXCEPTION(
      gnss::TransmitterRangeRate(model.position, Vector3(0.0, nan, 0.0)),
      std::invalid_argument);
  CHECK_EXCEPTION(
      gnss::TransmitterRangeRate(model.position, model.velocity, nan),
      std::invalid_argument);

  // Corrections need an orbit, with its state in meters.
  CHECK_EXCEPTION(model.withOrbitCorrections(nan), std::invalid_argument);
  CHECK_EXCEPTION(gnss::TransmitterRangeRate().withOrbitCorrections(0.0),
                  std::invalid_argument);
  CHECK_EXCEPTION(
      gnss::TransmitterRangeRate(kReceiver).withOrbitCorrections(0.0),
      std::invalid_argument);
  const gnss::TransmitterRangeRate kilometers(1e-3 * model.position,
                                              1e-3 * model.velocity);
  CHECK_EXCEPTION(kilometers.withOrbitCorrections(0.0), std::invalid_argument);
}

// Compare the derivatives of a prediction with numerical ones, for a satellite
// with a rough orbit and for a transmitter on the ground without corrections.
TEST(TransmitterRangeRate, Jacobians) {
  const Vector6 corrections = kOrbitError;
  for (const auto& model : {satellite(-90.0).withOrbitCorrections(200.0),
                            gnss::TransmitterRangeRate(
                                kNav.transformFrom(Point3(9e3, -4e3, 60)))}) {
    const std::function<double(const Point3&, const Vector3&, double,
                               const Vector6&)>
        f = [&model](const Point3& position, const Vector3& velocity,
                     double drift, const Vector6& value) {
          return model(position, velocity, drift, value);
        };
    const double drift = 2e-8;
    Matrix13 H1, H2;
    Matrix1 H3;
    Matrix16 H4;
    model(kReceiver, kVelocity, drift, corrections, H1, H2, H3, H4);
    EXPECT(assert_equal(
        numericalDerivative41(f, kReceiver, kVelocity, drift, corrections, 1.0),
        H1, 1e-7));
    EXPECT(assert_equal(
        numericalDerivative42(f, kReceiver, kVelocity, drift, corrections, 1.0),
        H2, 1e-8));
    EXPECT_DOUBLES_EQUAL(gnss::C_LIGHT, H3(0, 0), 1e-6);
    EXPECT(assert_equal(
        numericalDerivative44(f, kReceiver, kVelocity, drift, corrections, 1.0),
        H4, 1e-7));
  }
}

// A transmitter on the ground doesn't move while its signal travels, so both
// range-rate models agree. Its clock drift lowers the prediction.
TEST(TransmitterRangeRate, MatchesRangeRateOnTheGround) {
  const Point3 tower = kNav.transformFrom(Point3(9e3, -4e3, 60));
  const double drift = 2e-8, towerDrift = 5e-9;
  const double expected = gnss::RangeRate(tower, Vector3::Zero(), kReceiver,
                                          towerDrift)(kVelocity, drift);
  EXPECT_DOUBLES_EQUAL(
      expected,
      gnss::TransmitterRangeRate(tower, Vector3::Zero(), towerDrift)(
          kReceiver, kVelocity, drift),
      1e-9);
}

}  // namespace leo
/* ************************************************************************* */
namespace batches {

using leo::kNav;
const gnss::LeverArm kArm(Point3(0.4, -0.2, 1.1), Vector3(0.05, -0.1, 0.3));

// Graph variables in the navigation frame.
Values states() {
  Values values;
  const Pose3 pose(Rot3::RzRyRx(0.1, -0.2, 0.7), Point3(40, -25, 12));
  values.insert(P(0), pose);
  values.insert(X(0), pose.translation());
  values.insert(V(0), Vector3(21.0, -13.0, 2.0));
  values.insert(D(0), -4e-9);
  values.insert(T(1), 60.0);
  values.insert(T(2), -150.0);
  values.insert(T(3), 18.0);
  // The wrapper stores vectors with a dynamic size.
  values.insert(O(2), leo::kOrbitError);
  values.insert(O(3), Vector(Vector6{-400.0, 30.0, 20.0, 90.0, -50.0, 70.0}));
  return values;
}

// A tower and three satellites. All satellites have an unknown clock, and the
// last two also have a rough orbit.
std::vector<gnss::TransmitterRangeRate> transmitters() {
  return {gnss::TransmitterRangeRate(kNav.transformFrom(Point3(9e3, 0, 60))),
          leo::satellite(30.0, 2.1),
          leo::satellite(90.0, -1.4).withOrbitCorrections(120.0),
          leo::satellite(-120.0, 0.6).withOrbitCorrections(-60.0)};
}

template <class Factor>
void addAll(Factor& factor) {
  const auto models = transmitters();
  factor.add(models[0], 10.0, 0.5);
  factor.add(T(1), models[1], -20.0, 0.6);
  factor.add(T(2), O(2), models[2], 30.0, 0.7);
  factor.add(T(3), O(3), models[3], -40.0, 0.8);
}

// Compare the derivatives of a factor with numerical ones, and its fast
// linearization with the generic one.
template <class Factor>
bool checkDerivatives(const std::string& name, const Factor& factor) {
  const Values values = states();
  const auto fast = factor.linearize(values);
  const auto generic = factor.NoiseModelFactor::linearize(values);
  return internal::testFactorJacobians(name, factor, values, 1e-3, 1e-2) &&
         assert_equal(generic->augmentedInformation(),
                      fast->augmentedInformation(),
                      1e-9 * generic->augmentedInformation().norm());
}

// Check all four factors, with and without the receiver drift.
TEST(DopplerPositionFactor, Jacobians) {
  DopplerPositionFactor point(X(0), V(0), D(0), kNav);
  DopplerPositionFactorArm arm(P(0), V(0), D(0), kArm, kNav);
  SingleDifferenceDopplerPositionFactor difference(X(0), V(0), kNav);
  SingleDifferenceDopplerPositionFactorArm differenceArm(P(0), V(0), kArm,
                                                         kNav);
  addAll(point);
  addAll(arm);
  addAll(difference);
  addAll(differenceArm);
  EXPECT(checkDerivatives(name_, point));
  EXPECT(checkDerivatives(name_, arm));
  EXPECT(checkDerivatives(name_, difference));
  EXPECT(checkDerivatives(name_, differenceArm));
}

// Each residual is the prediction minus the rate correction and the
// measurement. The receiver frame and the lever arm only change how the antenna
// state is computed.
TEST(DopplerPositionFactor, ResidualsAndFrames) {
  const Values values = states();
  const Pose3 pose = kNav * values.at<Pose3>(P(0));
  const Vector3 bodyVelocity = kNav.rotation().rotate(values.at<Vector3>(V(0)));
  const Point3 position = kArm(pose);
  const Vector3 velocity = kArm(pose, bodyVelocity);
  const double drift = values.at<double>(D(0));

  const auto models = transmitters();
  const Vector4 expected{
      models[0](position, velocity, drift) - 10.0,
      models[1](position, velocity, drift) - 60.0 + 20.0,
      models[2](position, velocity, drift, leo::kOrbitError) + 150.0 - 30.0,
      models[3](position, velocity, drift, values.at<Vector6>(O(3))) - 18.0 +
          40.0};

  DopplerPositionFactorArm local(P(0), V(0), D(0), kArm, kNav);
  DopplerPositionFactorArm ecef(P(0), V(0), D(0), kArm);
  DopplerPositionFactor antenna(X(0), V(0), D(0));
  addAll(local);
  addAll(ecef);
  addAll(antenna);
  Values global = values;
  global.update(P(0), pose);
  global.update(V(0), bodyVelocity);
  Values atAntenna = values;
  atAntenna.update(X(0), position);
  atAntenna.update(V(0), velocity);
  EXPECT(assert_equal(Vector(expected), local.unwhitenedError(values), 1e-6));
  EXPECT(assert_equal(Vector(expected), ecef.unwhitenedError(global), 1e-6));
  EXPECT(
      assert_equal(Vector(expected), antenna.unwhitenedError(atAntenna), 1e-6));
}

// Keys that add() leaves out take no graph variable, and behave like variables
// that are zero.
TEST(DopplerPositionFactor, OptionalKeys) {
  DopplerPositionFactor factor(X(0), V(0), D(0), kNav);
  addAll(factor);
  EXPECT(assert_container_equality(
      KeyVector{X(0), V(0), D(0), T(1), T(2), T(3), O(2), O(3)},
      factor.keys()));
  EXPECT(factor.observationKeys(0).empty());
  EXPECT(assert_container_equality(KeyVector{T(1)}, factor.observationKeys(1)));
  EXPECT(assert_container_equality(KeyVector{T(2), O(2)},
                                   factor.observationKeys(2)));

  Values values = states();
  for (size_t i = 1; i < 4; ++i) values.update(T(i), 0.0);
  values.update(O(2), Vector6(Vector6::Zero()));
  values.update(O(3), Vector(Vector6::Zero()));
  DopplerPositionFactor known(X(0), V(0), D(0), kNav);
  for (size_t i = 0; i < 4; ++i)
    known.add(transmitters()[i], (i % 2 ? -10.0 : 10.0) * (i + 1));
  EXPECT(assert_equal(known.unwhitenedError(values),
                      factor.unwhitenedError(values), 1e-9));

  // Corrections need a rough orbit and six elements, and a key has one meaning.
  CHECK_EXCEPTION(factor.add(T(1), O(1), transmitters()[1], 0.0),
                  std::invalid_argument);
  values.update(O(3), Vector(Vector3(1.0, 2.0, 3.0)));
  CHECK_EXCEPTION(factor.unwhitenedError(values), std::exception);
  CHECK_EXCEPTION(factor.add(O(2), transmitters()[0], 0.0),
                  std::invalid_argument);
  CHECK_EXCEPTION(factor.add(T(1), T(1), transmitters()[0], 0.0),
                  std::invalid_argument);
  EXPECT_LONGS_EQUAL(4, factor.epoch().size());

  // A difference needs two observations, but keeps its variables until then.
  SingleDifferenceDopplerPositionFactor single(X(0), V(0), kNav);
  single.add(T(2), O(2), transmitters()[2], 0.0);
  std::vector<Matrix> H;
  EXPECT_LONGS_EQUAL(0, single.unwhitenedError(states(), H).size());
  EXPECT_LONGS_EQUAL(4, H.size());
  EXPECT_LONGS_EQUAL(1, H[2].cols());
  EXPECT_LONGS_EQUAL(6, H[3].cols());
}

// Differences don't depend on the receiver drift.
TEST(SingleDifferenceDopplerPositionFactor, EliminatesReceiverDrift) {
  const Values values = states();
  const Point3 position = kNav.transformFrom(values.at<Point3>(X(0)));
  const Vector3 velocity = kNav.rotation().rotate(values.at<Vector3>(V(0)));
  for (const double drift : {0.0, 3e-6}) {
    SingleDifferenceDopplerPositionFactor factor(X(0), V(0), kNav);
    for (const auto& model : transmitters())
      factor.add(model, model(position, velocity, drift), 0.1);
    EXPECT_LONGS_EQUAL(3, factor.dim());
    EXPECT(assert_equal(Vector(Vector3::Zero()), factor.unwhitenedError(values),
                        1e-6));
  }
}

}  // namespace batches
/* ************************************************************************* */
namespace positioning {

using leo::kNav;

// A receiver finds its position from four satellite passes. Every satellite has
// an unknown frequency and an orbit error, and the receiver clock drifts.
TEST(DopplerPositionFactor, LocatesReceiver) {
  const Point3 position(300.0, -200.0, 40.0);
  const Point3 ecefPosition = kNav.transformFrom(position);
  const std::array<double, 4> headings{0.5, 2.0, -1.2, -2.6};
  NonlinearFactorGraph graph;
  Values initial;
  initial.insert(X(0), Point3(40e3, -25e3, 3e3));
  initial.insert(V(0), Vector3(0.0, 0.0, 0.0));
  graph.addPrior(V(0), Vector3(0.0, 0.0, 0.0),
                 noiseModel::Isotropic::Sigma(3, 1e-6));
  for (size_t i = 0; i < headings.size(); ++i) {
    initial.insert(T(i), 0.0);
    initial.insert(O(i), Vector6(Vector6::Zero()));
    graph.addPrior(T(i), 0.0, noiseModel::Isotropic::Sigma(1, 300.0));
    // The simulated errors are known here, so that the solution is exact.
    graph.addPrior(O(i), Vector6((i + 1) * leo::kOrbitError / 4),
                   noiseModel::Isotropic::Sigma(6, 100.0));
  }
  for (size_t k = 0; k <= 20; ++k) {
    const double time = 20.0 * k - 200.0, drift = 1e-9 * k;
    initial.insert(D(k), 0.0);
    graph.addPrior(D(k), drift, noiseModel::Isotropic::Sigma(1, 1e-6));
    DopplerPositionFactor factor(X(0), V(0), D(k), kNav);
    for (size_t i = 0; i < headings.size(); ++i) {
      const auto model = leo::satellite(time - 40.0 * i, headings[i])
                             .withOrbitCorrections(time);
      const double rate = model(ecefPosition, Vector3::Zero(), drift,
                                (i + 1) * leo::kOrbitError / 4);
      factor.add(T(i), O(i), model, rate - 20.0 * (i + 1), 0.1);
    }
    graph.add(factor);
  }
  const Values actual = LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT(assert_equal(position, actual.at<Point3>(X(0)), 0.1));
}

}  // namespace positioning
/* ************************************************************************* */
int main() {
  TestResult tr;
  return TestRegistry::runAllTests(tr);
}
/* ************************************************************************* */
