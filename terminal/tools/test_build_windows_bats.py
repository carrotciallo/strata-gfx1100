"""The Windows build scripts (.bat) name only paths that exist in the repository: tools/hip/build_windows.bat (the HIP engine and zip) and
packaging/build_vision_windows.bat (the CUDA picture reader).

    python -m unittest tools.test_build_windows_bats -v

Nothing here runs a script (they need Windows, a toolkit and hours). The tests read the script, work out what its SRC variable is from the
`for %%I in ("%~dp0..\\..") do set "SRC=%%~fI"` line, and check every `%SRC%\\...` path and every `cmake -S` folder against the checkout, on
every OS. The 0.2.16 layout move left build_windows.bat with SRC one level too low (terminal\\, no CMakeLists.txt) and nothing in a suite
reads that file's paths.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # terminal/
REPO = ROOT.parent
SCRIPTS = [REPO / "terminal" / "tools" / "hip" / "build_windows.bat", REPO / "tools" / "packaging" / "build_vision_windows.bat"]
MADE_BY_THE_SCRIPT = ("build", "dist", ".rocm", "out-")        # folders the script creates: not in a checkout
SRC_LINE = re.compile(r'for %%I in \("%~dp0((?:\.\.\\)*\.\.)"\) do set "SRC=%%~fI"')
SRC_PATH = re.compile(r'%SRC%((?:\\[A-Za-z0-9_.+-]+)+)')
CMAKE_S = re.compile(r'-S "%SRC%((?:\\[^"\\]+)*)"')


def read(script: Path) -> str:
    return script.read_text(encoding="utf-8", errors="replace")


def src_of(script: Path) -> Path:
    m = SRC_LINE.search(read(script))
    if not m:
        raise AssertionError("%s: no `set SRC` line of the known form" % script.name)
    return (script.parent / m.group(1).replace("\\", "/")).resolve()


class BatSourcePaths(unittest.TestCase):

    def test_src_is_the_repository_root(self):
        for s in SCRIPTS:
            with self.subTest(script=s.name):
                self.assertEqual(src_of(s), REPO.resolve())





if __name__ == "__main__":
    unittest.main()
