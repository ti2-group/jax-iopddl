"""Install both CPU solvers in the same platform-specific API wheel."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from distutils.command.build_scripts import build_scripts


class Bounds(build_ext):
    def build_extension(self, ext):
        # Build the single-process lower-bound driver separately. The solver
        # executable uses different compiler flags and its own OpenMP runtime.
        target = Path(self.get_ext_fullpath(ext.name)).resolve()
        build = Path(self.build_temp).resolve() / "bounds"
        root = Path(__file__).parent.resolve()
        subprocess.run(
            ["cmake", "-S", root / "bounds", "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             f"-DPython_EXECUTABLE={sys.executable}",
             f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={target.parent}"], check=True,
        )
        subprocess.run(["cmake", "--build", build, "--target", "_toulbar",
                        "--parallel", os.getenv("BUILD_JOBS", "4")], check=True)
        if not target.is_file():
            raise RuntimeError(f"Missing lower-bound extension: {target}")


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
        help_text = subprocess.check_output([solver, "-h"], text=True)
        if "-w <nodes|global>" not in help_text or "--trace-greedy" not in help_text:
            raise RuntimeError("The static solver lacks the penalty or greedy ablation controls")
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
    ext_modules=[Extension("_toulbar", sources=[])],
    license_files=["LICENSE.md", "toulbar/LICENSE"],
    scripts=["build/iopddl", "build/jax-iopddl-contest"],
    cmdclass={"build_scripts": Solver, "build_ext": Bounds},
)
