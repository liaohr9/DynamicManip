import os
import glob
from setuptools import setup, find_packages

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "dynamic-augmentation"))

setup(
    name='dynamicaug',
    package_dir={'': SRC_ROOT},
    packages=find_packages(SRC_ROOT),
    py_modules=[
        'dynamicaug_core',
    ],
    include_package_data=True,
    data_files=[
        ('config', glob.glob(os.path.join(SRC_ROOT, 'config', '*.yaml'))),
    ],
)
