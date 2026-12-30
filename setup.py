"""Install both CPU solvers in the same platform-specific API wheel."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from setuptools import Distribution, setup
from distutils.command.build_scripts import build_scripts


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class Solver(build_scripts):
    def run(self):
        root = Path(__file__).parent.resolve()
        self.mkpath(self.build_dir)
        # Reuse a tested static solver when packaging on a host without static
        # libc. The release workflow checks its contents against the CMake build.
        solver = os.environ.get("IOPDDL_STATIC_BINARY")
        if not solver:
            subprocess.run(
                ["cmake", "-S", str(root), "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                 "-DIOPDDL_STATIC_SOLVER=ON"], check=True,
            )
            subprocess.run(
                ["cmake", "--build", "build", "--target", "iopddl", "-j4"], check=True
            )
            solver = "build/iopddl"
        shutil.copy(solver, Path(self.build_dir) / "iopddl")

        with TemporaryDirectory() as temp:
            contest = os.environ.get("IOPDDL_CONTEST_BINARY")
            if not contest:
                work = Path(temp) / "contest"
                scripts = root / "integrations/contest"
                bazel = os.environ.get("BAZEL_PATH") or shutil.which("bazel")
                if not bazel:
                    raise RuntimeError("Building the CPU runner requires Bazel 7.4.1")
                subprocess.run(["bash", scripts / "prepare.sh", work], check=True)
                subprocess.run(["bash", scripts / "build.sh", work, bazel], check=True)
                contest = work / "jax-iopddl-contest"
            version = subprocess.check_output([contest, "--version"], text=True)
            if not version.startswith("OR_TOOLS 9.12."):
                raise RuntimeError(f"Unexpected contest backend: {version}")
            shutil.copy(contest, Path(self.build_dir) / "jax-iopddl-contest")


setup(
    distclass=NativeDistribution,
    scripts=["build/iopddl", "build/jax-iopddl-contest"],
    cmdclass={"build_scripts": Solver},
)
