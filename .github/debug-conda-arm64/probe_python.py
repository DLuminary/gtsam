"""DEBUG ONLY, not for upstream: narrow down the osx-arm64 pickle failure.

Each case pickles one object in a fresh interpreter, so a crash in one case
cannot hide the others. The archive text is printed so it can be compared
with other platforms, together with the text around any reported offset.
The NhcFactor case is then repeated under macOS heap checking.
"""

import os
from pathlib import Path
import platform
import subprocess
import sys

SETUP = """
import pickle
import re
import gtsam
import numpy as np
from gtsam.symbol_shorthand import M, V, X
"""

CASES = {
    "Rot3": "obj = gtsam.Rot3.RzRyRx(0.02, -0.01, 0.03)",
    "Isotropic 0.5": "obj = gtsam.noiseModel.Isotropic.Sigma(2, 0.5)",
    "Isotropic 0.1": "obj = gtsam.noiseModel.Isotropic.Sigma(2, 0.1)",
    "Diagonal 0.1": "obj = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.1, 0.1]))",
    "PriorFactorPoint2 0.5": (
        "obj = gtsam.PriorFactorPoint2(0, np.ones(2), "
        "gtsam.noiseModel.Isotropic.Sigma(2, 0.5))"),
    "PriorFactorPoint2 0.1": (
        "obj = gtsam.PriorFactorPoint2(0, np.ones(2), "
        "gtsam.noiseModel.Isotropic.Sigma(2, 0.1))"),
    "NhcFactor 0.25": (
        "obj = gtsam.NhcFactor(X(0), V(0), np.array([0.01, -0.02, 0.05]), "
        "np.array([-1.3, 0.1, 0.2]), gtsam.noiseModel.Isotropic.Sigma(2, 0.25), "
        "gtsam.Rot3.RzRyRx(0.02, -0.01, 0.03))"),
    "NhcFactor 0.1": (
        "obj = gtsam.NhcFactor(X(0), V(0), np.array([0.01, -0.02, 0.05]), "
        "np.array([-1.3, 0.1, 0.2]), gtsam.noiseModel.Isotropic.Sigma(2, 0.1), "
        "gtsam.Rot3.RzRyRx(0.02, -0.01, 0.03))"),
    "NhcFactorCalib 0.1": (
        "obj = gtsam.NhcFactorCalib(X(0), V(0), M(0), np.array([0.01, -0.02, 0.05]), "
        "np.array([-1.3, 0.1, 0.2]), gtsam.noiseModel.Isotropic.Sigma(2, 0.1))"),
    "ImuFactor": """
params = gtsam.PreintegrationParams.MakeSharedD(9.81)
params.setAccelerometerCovariance(1e-7 * np.eye(3))
params.setGyroscopeCovariance(1e-8 * np.eye(3))
params.setIntegrationCovariance(1e-9 * np.eye(3))
pim = gtsam.PreintegratedImuMeasurements(
    params, gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3)))
pim.integrateMeasurement(np.zeros(3), np.zeros(3), 0.005)
obj = gtsam.ImuFactor(0, 1, 2, 3, 4, pim)
""",
}

ROUND_TRIP = """
state = obj.__getstate__()
text = state[0] if isinstance(state, tuple) else state
print("archive length", len(text))
print(text)
try:
    pickle.loads(pickle.dumps(obj))
    print("RESULT: round trip OK")
except Exception as error:
    print("RESULT: round trip FAILED:", error)
    found = re.search(r"offset (\\d+)", str(error))
    if found:
        offset = int(found.group(1))
        print("before offset:", repr(text[max(0, offset - 40):offset]))
        print("from offset:  ", repr(text[offset:offset + 40]))
"""


def run(name, code, env=None, prefix=()):
    print(f"===== {name}", flush=True)
    result = subprocess.run(
        [*prefix, sys.executable, "-I", "-c", SETUP + code + ROUND_TRIP],
        capture_output=True, text=True, timeout=600, env=env)
    print(result.stdout + result.stderr, flush=True)
    print(f"exit code {result.returncode}", flush=True)
    return result.returncode


def main():
    print("Python", sys.version)
    print("Machine", platform.machine(), platform.mac_ver())
    meta = Path(sys.prefix) / "conda-meta"
    for record in sorted(meta.glob("*.json")):
        if record.name.startswith(("libboost", "libcxx", "gtsam", "python-3")):
            print("package", record.stem)

    for name, code in CASES.items():
        run(name, code)

    if sys.platform != "darwin":
        return 0

    # Heap checking: scribble freed memory, guard block edges and check the
    # heap often, so a stray write fails where it happens.
    checked = dict(os.environ, MallocScribble="1", MallocPreScribble="1",
                   MallocGuardEdges="1", MallocCheckHeapStart="1",
                   MallocCheckHeapEach="1", MallocErrorAbort="1")
    run("NhcFactor 0.1 with heap checks", CASES["NhcFactor 0.1"], env=checked)

    # Guard Malloc puts every allocation on its own page, so an overrun or a
    # use after free crashes at once. lldb then prints the native stack.
    guarded = dict(os.environ,
                   DYLD_INSERT_LIBRARIES="/usr/lib/libgmalloc.dylib")
    code = run("NhcFactor 0.1 with Guard Malloc", CASES["NhcFactor 0.1"],
               env=guarded)
    if code != 0:
        # lldb is protected by SIP, so it drops DYLD_* variables from its own
        # environment; pass Guard Malloc to the process through lldb instead.
        run("NhcFactor 0.1 with Guard Malloc under lldb", CASES["NhcFactor 0.1"],
            prefix=("lldb", "--batch",
                    "-o", "settings set target.env-vars "
                          "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib",
                    "-o", "run", "-k", "bt all", "-k", "quit", "--"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
