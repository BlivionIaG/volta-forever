"""Exercise NVML lookup through ctypes, the path used by pynvml, without a GPU.

A stand-in for NVML answers 7.0 for the device whose handle is 1 (a V100) and 8.6 for any other (a
later card). Under the launcher the audit library answers the V100 7.5 (or what VF_CAPABILITY asks),
and the later card its own 8.6, to the same caller; decided at each answer, by the device's own
answer (the audit library is loaded before the driver can list the devices). Each setting runs in
three processes: one that asks about both devices, one that asks about the later card only (a
process that sees no V100), and one that asks about the V100 only. In none does the audit library
say anything of what is told (at VF_LOG_LEVEL=2), as the layer says nothing in a process without a
V100.

Run with python3 tests/proxy/nvml_capability.py path/to/libvf_audit.so.
"""
import _ctypes
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


MOCK = """
#include <stdint.h>
int nvmlDeviceGetCudaComputeCapability(void *device, int *major, int *minor) {
    if (!device || !major || !minor) return 2;
    *major = (uintptr_t)device == 1 ? 7 : 8;
    *minor = (uintptr_t)device == 1 ? 0 : 6;
    return 0;
}
"""


def check(library, expected, devices=(1, 2)):
    """The answers for the devices of `devices`, in that order: the V100 (1) `expected`, the later
    card (2) its own."""
    handle = ctypes.CDLL(str(library))
    query = handle.nvmlDeviceGetCudaComputeCapability
    integer = ctypes.c_int
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(integer), ctypes.POINTER(integer)]
    a, b = integer(), integer()
    for device in devices:
        assert query(device, ctypes.byref(a), ctypes.byref(b)) == 0
        assert (a.value, b.value) == (expected if device == 1 else (8, 6)), (device, a.value, b.value)
    assert query(None, ctypes.byref(a), ctypes.byref(b)) == 2
    assert query(devices[0], None, ctypes.byref(b)) == 2
    _ctypes.dlclose(handle._handle)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 tests/proxy/nvml_capability.py AUDIT_LIBRARY (the layer's, as dist/lib/libvf_audit.so)")
    if sys.argv[1] == "--probe":
        directory = Path(sys.argv[2])
        expected = tuple(map(int, sys.argv[3].split(".")))
        devices = {"both": (1, 2), "later": (2,), "v100": (1,)}[sys.argv[4]]
        check(directory / "libnvidia-ml.so.1", expected, devices)
        check(directory / "libunrelated.so", (7, 0), devices)
        check(directory / "libnvidia-ml.so.1", expected, devices)
        # A native caller with a DT_NEEDED reference to NVML uses the same wrapper.
        if 1 in devices:
            assert ctypes.CDLL(str(directory / "libconsumer.so")).probe() == 10 * expected[0] + expected[1]
    else:
        audit = Path(sys.argv[1]).resolve(strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            mock = directory / "libnvidia-ml.so.1"
            subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(mock)],
                           input=MOCK, text=True, check=True)
            shutil.copyfile(mock, directory / "libunrelated.so")
            subprocess.run(["cc", "-shared", "-fPIC", "-o", str(directory / "libconsumer.so"),
                            "-x", "c", "-", "-L", tmp, "-l:libnvidia-ml.so.1", "-Wl,-rpath,$ORIGIN"],
                           input="""extern int nvmlDeviceGetCudaComputeCapability(void *, int *, int *);
                           int probe(void) {
                               int major, minor;
                               return nvmlDeviceGetCudaComputeCapability((void *)1, &major, &minor)
                                   ? -1 : 10 * major + minor;
                           }""", text=True, check=True)
            env = {k: v for k, v in os.environ.items() if k not in ("VOLTA_FOREVER", "VF_CAPABILITY", "VF_LOG")}
            env["LD_AUDIT"] = str(audit)
            env["VF_LOG_LEVEL"] = "2"
            for settings, expected in [
                ({}, "7.0"),
                ({"VOLTA_FOREVER": "test"}, "7.5"),
                ({"VOLTA_FOREVER": "test", "VF_CAPABILITY": "8.0"}, "8.0"),
                ({"VOLTA_FOREVER": "test", "VF_CAPABILITY": "12.0"}, "12.0"),
                ({"VOLTA_FOREVER": "test", "VF_CAPABILITY": "4294967295.0"}, "7.5"),
                # Below the GPU's 7.0: not used.
                ({"VOLTA_FOREVER": "test", "VF_CAPABILITY": "6.1"}, "7.5"),
            ]:
                for devices in ("both", "later", "v100"):
                    done = subprocess.run([sys.executable, __file__, "--probe", tmp, expected, devices],
                                          env={**env, **settings}, capture_output=True, text=True)
                    assert done.returncode == 0, (settings, devices, done.stderr)
                    said = [line for line in done.stderr.splitlines() if "told" in line or "capabilit" in line]
                    assert not said, (settings, devices, said)
            print("PASS nvml_capability: a V100 is told what the layer tells, a later card its own, and nothing "
                  "is said of it")
