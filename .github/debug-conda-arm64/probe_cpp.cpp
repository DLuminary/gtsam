// DEBUG ONLY, not for upstream. Narrows down the osx-arm64 conda failure
// "input stream error-at offset 224" by testing, from the bottom up:
//   1. libc++ number parsing on its own,
//   2. a Boost text archive of plain doubles,
//   3. GTSAM text archives of the failing objects, from C++ (one module).
#include <gtsam/base/serialization.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NhcFactor.h>

#include <boost/serialization/export.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/version.hpp>

#include <cstdio>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

BOOST_CLASS_EXPORT(gtsam::noiseModel::Gaussian)
BOOST_CLASS_EXPORT(gtsam::noiseModel::Diagonal)
BOOST_CLASS_EXPORT(gtsam::noiseModel::Constrained)
BOOST_CLASS_EXPORT(gtsam::noiseModel::Isotropic)
BOOST_CLASS_EXPORT(gtsam::noiseModel::Unit)
BOOST_CLASS_EXPORT(gtsam::PreintegratedImuMeasurements)

namespace {

void printContext(const std::string& text, const std::string& message) {
  const auto at = message.find("offset ");
  if (at == std::string::npos) return;
  const size_t offset = std::stoul(message.substr(at + 7));
  const size_t begin = offset < 40 ? 0 : offset - 40;
  std::printf("    before offset: [%s]\n",
              text.substr(begin, offset - begin).c_str());
  std::printf("    from offset:   [%s]\n", text.substr(offset, 40).c_str());
}

template <class T>
void roundTrip(const char* name, const T& object) {
  const std::string text = gtsam::serialize(object);
  std::printf("%s: archive length %zu\n%s\n", name, text.size(), text.c_str());
  try {
    T restored;
    gtsam::deserialize(text, restored);
    std::printf("%s: round trip %s\n", name,
                object.equals(restored, 1e-9) ? "OK" : "MISMATCH");
  } catch (const std::exception& error) {
    std::printf("%s: deserialize threw: %s\n", name, error.what());
    printContext(text, error.what());
  }
}

}  // namespace

int main() {
  std::printf("Boost %s\n", BOOST_LIB_VERSION);

  // 1. libc++ alone. The 7 after each number checks where parsing stopped.
  const char* tokens[] = {"1.00000000000000006e-01", "1.00000000000000000e+01",
                          "4.00000000000000000e+00", "-1.30000000000000004e+00",
                          "9.99500056663777836e-01"};
  for (const char* token : tokens) {
    std::istringstream in(std::string(token) + " 7");
    double value = 0.0;
    int next = 0;
    in >> value;
    const bool parsed = !in.fail();
    const auto position = static_cast<long long>(in.tellg());
    in >> next;
    std::printf("libc++ %-25s parsed=%d value=%.17g position=%lld next=%d\n",
                token, parsed, value, position, next);
  }

  // 2. A Boost text archive of plain doubles, the noise model's values.
  const std::vector<double> values = {0.1, 0.1, 10.0, 10.0, 0.1, 10.0,
                                      0.01, -0.02, 0.05, -1.3, 0.1, 0.2};
  std::ostringstream out;
  {
    boost::archive::text_oarchive archive(out);
    archive << values;
  }
  std::printf("doubles: %s\n", out.str().c_str());
  try {
    std::istringstream in(out.str());
    boost::archive::text_iarchive archive(in);
    std::vector<double> loaded;
    archive >> loaded;
    std::printf("doubles: round trip %s\n", loaded == values ? "OK" : "MISMATCH");
  } catch (const std::exception& error) {
    std::printf("doubles: deserialize threw: %s\n", error.what());
    printContext(out.str(), error.what());
  }

  // 3. GTSAM objects, with the noise model the Python test uses (0.1) and
  // the one the C++ test uses (0.25).
  using gtsam::symbol_shorthand::V;
  using gtsam::symbol_shorthand::X;
  for (const double sigma : {0.1, 0.25}) {
    const auto model = gtsam::noiseModel::Isotropic::Sigma(2, sigma);
    const gtsam::NhcFactor factor(X(0), V(0), gtsam::Vector3(0.01, -0.02, 0.05),
                                  gtsam::Vector3(-1.3, 0.1, 0.2), model,
                                  gtsam::Rot3::RzRyRx(0.02, -0.01, 0.03));
    std::printf("--- sigma %.2f\n", sigma);
    roundTrip("NhcFactor", factor);
  }

  auto params = gtsam::PreintegrationParams::MakeSharedD(9.81);
  params->setAccelerometerCovariance(1e-7 * gtsam::I_3x3);
  params->setGyroscopeCovariance(1e-8 * gtsam::I_3x3);
  params->setIntegrationCovariance(1e-9 * gtsam::I_3x3);
  gtsam::PreintegratedImuMeasurements pim(params, gtsam::imuBias::ConstantBias());
  pim.integrateMeasurement(gtsam::Vector3::Zero(), gtsam::Vector3::Zero(), 0.005);
  roundTrip("ImuFactor", gtsam::ImuFactor(0, 1, 2, 3, 4, pim));
  return 0;
}
