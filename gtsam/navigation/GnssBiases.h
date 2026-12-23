/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file GnssBiases.h
 * Receiver biases that an epoch shares, with one coefficient per observation.
 *
 * Inter-system biases and the GLONASS inter-frequency bias work like the zenith
 * wet delay in PppPolicy: the keys are given once per epoch, and every
 * observation brings its own coefficients. An epoch can share any number of
 * them, so it only needs the biases of the satellites in view.
 */
#pragma once

#include <gtsam/navigation/PseudorangeFactor.h>

namespace gtsam::gnss {

/// Let the epochs of any policy share biases, each a scalar in meters. A bias
/// adds its value times the coefficient of the observation to the range.
template <class Policy>
class BiasedPolicy : public Policy {
  static_assert(std::is_empty_v<Policy>, "The policy must not have a state");
  Matrix coefficients_;  ///< One row per observation, one column per bias.

 public:
  static constexpr bool hasBiases = true;

  size_t size() const { return coefficients_.rows(); }
  size_t biasCount() const { return coefficients_.cols(); }
  const Matrix& coefficients() const { return coefficients_; }

  /// Add the bias keys to those the epoch shares, before any observation.
  void share(const KeyVector& biasKeys, KeyVector& keys) {
    for (Key key : biasKeys) {
      if (std::find(keys.begin(), keys.end(), key) != keys.end())
        throw std::invalid_argument("GNSS key used for different variables");
      keys.push_back(key);
    }
    coefficients_.resize(0, biasKeys.size());
  }

  /// Check the coefficients of an observation: one per bias, or none at all.
  void check(const Vector& coefficients) const {
    if (coefficients.size() && (coefficients.size() != coefficients_.cols() ||
                                !coefficients.allFinite()))
      throw std::invalid_argument("GNSS epoch needs one coefficient per bias");
  }

  /// Follow the epoch, whose new observation has no biases yet.
  void append() {
    coefficients_.conservativeResize(coefficients_.rows() + 1, Eigen::NoChange);
    coefficients_.bottomRows<1>().setZero();
  }

  /// Give the last observation its coefficients.
  void setLast(const Vector& coefficients) {
    if (coefficients.size())
      coefficients_.bottomRows<1>() = coefficients.transpose();
  }

  /// Add the range errors that the biases cause, given their first key.
  template <class Column>
  void addErrors(const Values& values, const Key* keys, Column& errors,
                 double sign = 1.0) const {
    for (Eigen::Index j = 0; j < coefficients_.cols(); ++j)
      errors += sign * values.at<double>(keys[j]) * coefficients_.col(j);
  }

  void print() const { gtsam::print(coefficients_, "  bias coefficients: "); }

  bool equals(const BiasedPolicy& other, double tol = 1e-9) const {
    return equal_with_abs_tol(coefficients_, other.coefficients_, tol);
  }

#if GTSAM_ENABLE_BOOST_SERIALIZATION
  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& BOOST_SERIALIZATION_NVP(coefficients_);
  }
#endif
};

}  // namespace gtsam::gnss

namespace gtsam {

/// Pseudoranges of one receiver epoch that share a clock and any biases.
class BiasedPseudorangeFactor
    : public gnss::MeasurementFactor<
          gnss::Pseudorange, false, std::tuple<Vector3>, std::tuple<double>,
          gnss::BiasedPolicy<gnss::EpochPolicy<gnss::Pseudorange>>> {
 public:
  BiasedPseudorangeFactor() = default;

  BiasedPseudorangeFactor(
      Key positionKey, Key clockKey, const KeyVector& biasKeys,
      const noiseModel::mEstimator::Base::shared_ptr& robust = nullptr)
      : MeasurementFactor({positionKey, clockKey}, robust) {
    policy_.share(biasKeys, keys_);
  }

  /// Append an observation with one coefficient per bias, or without biases.
  void add(const gnss::Pseudorange& model, double measured, double sigma = 1.0,
           const Vector& coefficients = Vector()) {
    policy_.check(coefficients);
    addIndependent({}, model, measured, sigma);
    policy_.setLast(coefficients);
  }

  NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<BiasedPseudorangeFactor>(*this);
  }

 private:
#if GTSAM_ENABLE_BOOST_SERIALIZATION
  friend class boost::serialization::access;
  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    serializeBatch(ar, *this);
  }
#endif
};

/// Code differences to a base station that share any biases, without a clock.
class BiasedDoubleDifferencePseudorangeFactor
    : public gnss::ClockEliminatingMeasurementFactor<
          gnss::DifferencedPseudorange, false, 0,
          gnss::BiasedPolicy<
              gnss::RangePolicy<gnss::DifferencedPseudorange, 0, false>>> {
 public:
  BiasedDoubleDifferencePseudorangeFactor() = default;

  BiasedDoubleDifferencePseudorangeFactor(
      Key positionKey, const KeyVector& biasKeys,
      ClockElimination mode = ClockElimination::DoubleDifference,
      const noiseModel::mEstimator::Base::shared_ptr& robust = nullptr)
      : ClockEliminatingMeasurementFactor(positionKey, mode, robust) {
    policy_.share(biasKeys, keys_);
  }

  /// Append an observation with one coefficient per bias, or without biases.
  void add(const gnss::DifferencedPseudorange& model, double measured,
           double sigma = 1.0, const Vector& coefficients = Vector()) {
    policy_.check(coefficients);
    addClockEliminated({}, model, measured, sigma);
    policy_.setLast(coefficients);
  }

  NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<BiasedDoubleDifferencePseudorangeFactor>(*this);
  }

 private:
#if GTSAM_ENABLE_BOOST_SERIALIZATION
  friend class boost::serialization::access;
  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    serializeClockBatch(ar, *this);
  }
#endif
};

template <>
struct traits<BiasedPseudorangeFactor>
    : public Testable<BiasedPseudorangeFactor> {};

template <>
struct traits<BiasedDoubleDifferencePseudorangeFactor>
    : public Testable<BiasedDoubleDifferencePseudorangeFactor> {};

}  // namespace gtsam
