"""Build metadata used only by the Scala wheel staging tree."""

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class ScalaDistribution(Distribution):
    def has_ext_modules(self):
        # Install the JNI binary and the package in platlib.
        return True


class ScalaWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        # The JNI library depends on its platform, with no dependency on CPython.
        return "py3", "none", platform


setup(
    distclass=ScalaDistribution,
    cmdclass={"bdist_wheel": ScalaWheel},
    include_package_data=False,
)
