/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file testGnssBiases.cpp
 * Factors with shared biases against the existing ones with corrected
 * measurements.
 */
#include <CppUnitLite/TestHarness.h>
#include <gtsam/navigation/CarrierPhaseFactor.h>
#include <gtsam/navigation/GnssBiases.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/factorTesting.h>

using namespace gtsam;
using Loss = noiseModel::mEstimator::Base::shared_ptr;

namespace {
const Point3 kReceiver(-3813000.0, 3554000.0, 3662000.0);
const Point3 kBase = kReceiver + Point3(-900.0, 500.0, -20.0);
const Key kX = 0, kClock = 1;
// Inter-system biases of Galileo and GLONASS, and the GLONASS
// inter-frequency bias, whose coefficient is the frequency channel.
const KeyVector kBiases{2, 3, 4};
const Vector3 kTruth(-7.4, 11.2, 0.83);

struct Satellite {
  Point3 position;
  Vector3 coefficients;
  double error;
};

// Two GPS, two Galileo and four GLONASS satellites. The last one is bad.
std::vector<Satellite> satellites() {
  const std::vector<std::pair<Vector3, Vector3>> all{
      {{-0.9, 0.3, 0.4}, {0, 0, 0}},  {{-0.2, 0.9, 0.5}, {0, 0, 0}},
      {{-0.6, 0.1, 0.8}, {1, 0, 0}},  {{-0.3, 0.6, 0.9}, {1, 0, 0}},
      {{-0.95, 0.6, 0.1}, {0, 1, 3}}, {{-0.1, 0.4, 0.9}, {0, 1, 5}},
      {{-0.7, 0.7, 0.2}, {0, 1, -4}}, {{-0.5, 0.2, 0.7}, {0, 1, -7}}};
  const std::vector<double> errors{0.4, -0.7, 0.2, 0.9, -0.3, 0.6, -0.5, 25.0};
  std::vector<Satellite> result;
  for (size_t i = 0; i < all.size(); ++i)
    result.push_back({kReceiver + 2.2e7 * all[i].first.normalized(),
                      all[i].second, errors[i]});
  return result;
}

double range(const Satellite& s) {
  return gnss::geometricRange(s.position, kReceiver);
}

const std::vector<Loss> kLosses{
    nullptr, noiseModel::mEstimator::Cauchy::Create(
                 2.3849, noiseModel::mEstimator::Base::Scalar)};

// Any other batch gets biases in the same way, here phase with ambiguities.
class BiasedPhaseFactor
    : public gnss::MeasurementFactor<
          gnss::DifferencedCarrierPhase, false, std::tuple<Vector3>,
          std::tuple<double>,
          gnss::BiasedPolicy<
              gnss::RangePolicy<gnss::DifferencedCarrierPhase, 1, false>>> {
 public:
  BiasedPhaseFactor(const KeyVector& biasKeys, const Loss& loss)
      : MeasurementFactor({kX, kClock}, loss) {
    policy_.share(biasKeys, keys_);
  }
  void add(Key ambiguityKey, const gnss::DifferencedCarrierPhase& model,
           double measured, double sigma, const Vector& coefficients) {
    policy_.check(coefficients);
    addIndependent({ambiguityKey}, model, measured, sigma);
    policy_.setLast(coefficients);
  }
};

Values estimate(bool clock) {
  Values values;
  values.insert(kX, Point3(kReceiver + Point3(1.0, -2.0, 0.5)));
  if (clock) values.insert(kClock, 1e-7);
  for (size_t j = 0; j < 3; ++j) values.insert(kBiases[j], kTruth[j]);
  return values;
}
}  // namespace

/* ************************************************************************* */
TEST(GnssBiases, Pseudorange) {
  const Values values = estimate(true);
  for (const Loss& loss : kLosses) {
    BiasedPseudorangeFactor biased(kX, kClock, kBiases, loss);
    PseudorangeFactor corrected(kX, kClock, loss);
    for (const auto& s : satellites()) {
      const double measured = range(s) + 30.0 + s.error;
      if (s.coefficients.isZero())  // GPS needs no coefficients.
        biased.add(s.position, measured, 0.8);
      else
        biased.add(s.position, measured, 0.8, s.coefficients);
      corrected.add(s.position, measured - s.coefficients.dot(kTruth), 0.8);
    }
    EXPECT_LONGS_EQUAL(5, biased.size());
    EXPECT_DOUBLES_EQUAL(corrected.error(values), biased.error(values), 1e-6);
    if (!loss) EXPECT_CORRECT_FACTOR_JACOBIANS(biased, values, 1e-5, 1e-3);
  }
}

/* ************************************************************************* */
// One batch holds all systems, although the receiver clock is eliminated.
TEST(GnssBiases, ClockElimination) {
  const Values values = estimate(false);
  for (const auto mode :
       {ClockElimination::DoubleDifference, ClockElimination::Projection}) {
    for (const Loss& loss : kLosses) {
      BiasedDoubleDifferencePseudorangeFactor biased(kX, kBiases, mode, loss);
      DoubleDifferencePseudorangeFactor corrected(kX, mode, loss);
      for (const auto& s : satellites()) {
        const gnss::DifferencedPseudorange model(kBase, s.position, s.position);
        const double measured =
            range(s) - gnss::geometricRange(s.position, kBase) + s.error;
        biased.add(model, measured, 0.8, s.coefficients);
        corrected.add(model, measured - s.coefficients.dot(kTruth), 0.8);
      }
      EXPECT_LONGS_EQUAL(4, biased.size());
      EXPECT_DOUBLES_EQUAL(corrected.error(values), biased.error(values), 1e-6);
      if (!loss) EXPECT_CORRECT_FACTOR_JACOBIANS(biased, values, 1e-5, 1e-3);
    }
  }
}

/* ************************************************************************* */
TEST(GnssBiases, CarrierPhaseWithAmbiguities) {
  Values values = estimate(true);
  for (const Loss& loss : kLosses) {
    BiasedPhaseFactor biased(kBiases, loss);
    ReceiverDifferenceCarrierPhaseFactor corrected(kX, kClock, loss);
    for (const auto& s : satellites()) {
      const gnss::DifferencedCarrierPhase model(0.19, kBase, s.position,
                                                s.position);
      const double measured = range(s) -
                              gnss::geometricRange(s.position, kBase) + 30.0 +
                              0.01 * s.error;
      const Key ambiguity = 20 + biased.dim();
      if (!values.exists(ambiguity))
        values.insert(ambiguity, 3.0 + biased.dim());
      biased.add(ambiguity, model, measured, 0.01, s.coefficients);
      corrected.add(ambiguity, model, measured - s.coefficients.dot(kTruth),
                    0.01);
    }
    EXPECT_LONGS_EQUAL(5 + 8, biased.size());
    const double expected = corrected.error(values);
    EXPECT_DOUBLES_EQUAL(expected, biased.error(values), 1e-9 * expected);
    if (!loss) EXPECT_CORRECT_FACTOR_JACOBIANS(biased, values, 1e-3, 1e-2);
  }
}

/* ************************************************************************* */
// The same class serves epochs with no, one or three biases.
TEST(GnssBiases, EpochsWithDifferentSystems) {
  NonlinearFactorGraph graph;
  Values start;
  start.insert(kX, Point3(kReceiver + Point3(30.0, -20.0, 10.0)));
  for (Key key : kBiases) start.insert(key, 0.0);
  const auto all = satellites();
  for (size_t count : {0, 1, 3}) {
    const Key clock = 10 + count;
    start.insert(clock, 0.0);
    const KeyVector biases(kBiases.begin(), kBiases.begin() + count);
    BiasedPseudorangeFactor factor(kX, clock, biases);
    for (const auto& s : all) {
      if (!s.coefficients.tail(3 - count).isZero()) continue;
      factor.add(s.position, range(s) + 30.0 + s.coefficients.dot(kTruth), 1.0,
                 s.coefficients.head(count));
    }
    EXPECT_LONGS_EQUAL(2 + count, factor.size());
    EXPECT_LONGS_EQUAL(count == 0 ? 2 : count == 1 ? 4 : 8, factor.dim());
    graph.add(factor);
  }
  const Values result = LevenbergMarquardtOptimizer(graph, start).optimize();
  EXPECT(assert_equal(kReceiver, result.at<Point3>(kX), 1e-4));
  for (size_t j = 0; j < 3; ++j)
    EXPECT_DOUBLES_EQUAL(kTruth[j], result.at<double>(kBiases[j]), 1e-4);
}

/* ************************************************************************* */
TEST(GnssBiases, RefusesWrongInput) {
  CHECK_EXCEPTION(BiasedPseudorangeFactor(kX, kClock, {kClock}),
                  std::invalid_argument);
  CHECK_EXCEPTION(BiasedPseudorangeFactor(kX, kClock, {2, 2}),
                  std::invalid_argument);
  BiasedPseudorangeFactor factor(kX, kClock, kBiases);
  const auto s = satellites();
  factor.add(s[0].position, range(s[0]));
  const auto before = factor.clone();
  CHECK_EXCEPTION(factor.add(s[2].position, range(s[2]), 1.0, Vector2(1, 0)),
                  std::invalid_argument);
  CHECK_EXCEPTION(
      factor.add(s[2].position, range(s[2]), 1.0, Vector3(1, 0, NAN)),
      std::invalid_argument);
  EXPECT(factor.equals(*before));
  factor.add(s[2].position, range(s[2]), 1.0, Vector3(1, 0, 0));
  BiasedPseudorangeFactor other(kX, kClock, kBiases);
  other.add(s[0].position, range(s[0]));
  other.add(s[2].position, range(s[2]), 1.0, Vector3(0, 1, 0));
  EXPECT(!factor.equals(other));
}

/* ************************************************************************* */
int main() {
  TestResult tr;
  return TestRegistry::runAllTests(tr);
}
/* ************************************************************************* */
