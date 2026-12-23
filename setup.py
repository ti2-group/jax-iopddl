"""Install the solver as a platform-specific wheel script alongside the API."""

from pathlib import Path
import subprocess
from setuptools import Distribution, setup
from distutils.command.build_scripts import build_scripts


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class Solver(build_scripts):
    def run(self):
        root = Path(__file__).parent.resolve()
        subprocess.run(
            [
                "cmake",
                "-S",
                str(root),
                "-B",
                "build",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DIOPDDL_STATIC_SOLVER=ON",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", "build", "--target", "iopddl", "-j4"], check=True
        )
        self.mkpath(self.build_dir)
        self.copy_file("build/iopddl", self.build_dir)


setup(
    distclass=NativeDistribution,
    scripts=["build/iopddl"],
    cmdclass={"build_scripts": Solver},
)
