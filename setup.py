from setuptools import find_packages, setup


setup(
    name="sahgm",
    version="0.1.0",
    description="Semantic Alignment and Hierarchical Gradient Mapping for heterogeneous vehicle-cloud LLM collaboration",
    packages=find_packages(),
    install_requires=[
        "pyyaml>=6.0",
        "numpy>=1.24",
        "torch>=2.0",
    ],
    python_requires=">=3.10",
)
