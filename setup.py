import os
import shutil
import subprocess
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class NativeBuildPy(_build_py):
    """Optionally compile native C/CMake libraries when SWEEP_BUILD_NATIVE=1."""

    def run(self):
        super().run()
        if os.environ.get("SWEEP_BUILD_NATIVE", "0") != "1":
            return

        root = Path(__file__).resolve().parent
        cmake = shutil.which("cmake")
        if cmake:
            build_dir = root / "build"
            portable = os.environ.get("SWEEP_PORTABLE", "OFF")
            subprocess.run(
                [cmake, "-S", str(root), "-B", str(build_dir), f"-DSWEEP_PORTABLE={portable}"],
                check=True,
            )
            subprocess.run(
                [cmake, "--build", str(build_dir), "--config", "Release"],
                check=True,
            )


setup(cmdclass={"build_py": NativeBuildPy})
