#!/usr/bin/env python
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="stga-net",
    version="1.0.0",
    author="Research Lab",
    description="STGA-Net: Semi-Supervised Medical Image Segmentation via "
                "Differential Geometry Prior",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YourUsername/CA-Net-PVT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.7",
    install_requires=[
        "torch>=1.10.0",
        "torchvision>=0.11.0",
        "timm>=0.6.0",
        "numpy>=1.19.0",
        "scipy>=1.5.0",
        "Pillow>=8.0.0",
        "matplotlib>=3.3.0",
        "pyyaml>=5.4.0",
    ],
)
