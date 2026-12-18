"""sycl/setup_intel.py: an Intel GPU built into the processor (Lunar Lake, Arrow Lake on xe) is never taken for a discrete Arc card.

Before, an xe GPU outside the id table was listed as a card named "Intel GPU <id> (xe)", sized by its PCI BAR 2 (the graphics
aperture, not memory) and sent down the container route. Now Level Zero's integrated flag decides (ZE_DEVICE_PROPERTY_FLAG_INTEGRATED,
read through sysman), the discrete id ranges when Level Zero cannot say, never the PCI slot; setup then says integrated Intel
graphics are not supported yet and points at ./setup.sh (the CPU or another card). The A750 is unchanged. Fake sysfs trees, a fake
Level Zero; no GPU.

    python -m unittest tools.test_setup_intel_igpu
"""
from __future__ import annotations

import ctypes
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAR_256M = "0x0000000000000000 0x0000000000000000 0x0000000000000000\n" * 2 + "0x0000004000000000 0x000000400fffffff 0x000000000014220c\n"


def setup_intel():
    spec = importlib.util.spec_from_file_location("setup_intel_igpu_test", ROOT.parent / "engine" / "sycl" / "setup_intel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod




class LevelZeroFlag(unittest.TestCase):
    """serve/telemetry.py _Zes.integrated(): ZE_DEVICE_PROPERTY_FLAG_INTEGRATED from zesDeviceGetProperties, through a fake loader."""

    def zes(self, vendor=0x8086, flags=0, rc=0):
        from serve import telemetry

        def get_properties(dev, buf):
            assert ctypes.c_uint32.from_buffer(buf, 0).value == 0x1 and ctypes.c_uint32.from_buffer(buf, 16).value == 0x3
            ctypes.c_uint32.from_buffer(buf, 36).value = vendor
            ctypes.c_uint32.from_buffer(buf, 44).value = flags
            return rc
        z = telemetry._Zes.__new__(telemetry._Zes)
        z.lib, z.dev, z.mems = mock.Mock(zesDeviceGetProperties=get_properties), ctypes.c_void_p(1), []
        return z

    def test_the_flag_says_integrated_or_not(self):
        self.assertIs(self.zes(flags=0x1).integrated(), True)
        self.assertIs(self.zes(flags=0x4).integrated(), False)

    def test_an_error_or_a_foreign_layout_says_nothing(self):
        self.assertIsNone(self.zes(rc=0x78000001).integrated())
        self.assertIsNone(self.zes(vendor=0).integrated())

    def test_no_runtime_says_nothing(self):
        from serve import telemetry
        z = telemetry._Zes.__new__(telemetry._Zes)
        z.lib, z.dev, z.mems = None, None, []
        self.assertIsNone(z.integrated())


if __name__ == "__main__":
    unittest.main()
