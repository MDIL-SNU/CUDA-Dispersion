import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class CudaWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return 'py3', 'none', platform


class BuildPython(build_py):
    def run(self):
        with ThreadPoolExecutor(max_workers=2) as executor:
            builds = [executor.submit(self._build_library, order) for order in (3, 4)]
            for build in builds:
                build.result()
        super().run()
        for i in (3, 4):
            header = f'cudad{i}.h'
            self.copy_file(
                str(ROOT / f'd{i}' / 'src' / header),
                str(Path(self.build_lib) / f'cuda_d{i}' / header),
            )

    @staticmethod
    def _build_library(order):
        directory = ROOT / f'd{order}'
        library = directory / 'python' / f'cuda_d{order}' / f'libcudad{order}.so'
        if library.is_file():
            return

        env = os.environ.copy()
        if 'CUDA_ARCHS' in env:
            env.setdefault(f'CUDAD{order}_ARCHS', env['CUDA_ARCHS'])
        with TemporaryDirectory(dir=library.parent) as staging:
            staged_library = Path(staging) / library.name
            env[f'CUDAD{order}_OUT'] = str(staged_library)
            subprocess.run(['bash', str(directory / 'build.sh')], env=env, check=True)
            staged_library.replace(library)


setup(
    distclass=BinaryDistribution,
    cmdclass={'bdist_wheel': CudaWheel, 'build_py': BuildPython},
)
