"""cellsplit: the native modules are package data built by tools/build_extension.py.

One binary serves every Python from 2.7 (c2py23), hence wheels tagged
py2.py3-none-<platform>. The CUDA module is built when nvcc is on the PATH;
CELLSPLIT_CUDA=yes makes it an error if it cannot be, no leaves it out."""
import os
import re
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel
    except ImportError:
        bdist_wheel = None

HERE = os.path.dirname(os.path.abspath(__file__))


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return True


class build_native(build_py):
    """Python files, then the native modules straight into the build directory."""

    def run(self):
        build_py.run(self)
        out = os.path.join(HERE, "cellsplit") if getattr(self, "editable_mode", False) \
            else os.path.join(self.build_lib, "cellsplit")
        subprocess.check_call([sys.executable, os.path.join(HERE, "tools", "build_extension.py"),
                               "--out", out, "--build", os.path.join(HERE, "build", "setup")])


cmdclass = {"build_py": build_native}
if bdist_wheel is not None:
    class wheel_any_python(bdist_wheel):
        def finalize_options(self):
            bdist_wheel.finalize_options(self)
            self.root_is_pure = False

        def get_tag(self):
            return "py2.py3", "none", bdist_wheel.get_tag(self)[2]
    cmdclass["bdist_wheel"] = wheel_any_python

with open(os.path.join(HERE, "cellsplit", "__init__.py")) as f:
    version = re.search(r'^version = "([^"]+)"', f.read(), re.M).group(1)
with open(os.path.join(HERE, "README.md")) as f:
    readme = f.read()

setup(name="cellsplit", version=version, license="MIT",
      description="Split voxels and pixels over bins in exact integer arithmetic (CPU and CUDA)",
      long_description=readme, long_description_content_type="text/markdown",
      author="Jon Wright", author_email="wright@esrf.fr", url="https://github.com/jonwright/cellsplit",
      packages=["cellsplit"], distclass=PlatformDistribution, cmdclass=cmdclass,
      install_requires=["numpy"], python_requires=">=2.7")
