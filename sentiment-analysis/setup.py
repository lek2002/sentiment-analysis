from setuptools import setup, find_packages

setup(
    name="sentiment-analysis",
    version="1.0.0",
    description="Customer review sentiment classifier using scikit-learn and NLTK",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "scikit-learn>=1.3.0",
        "nltk>=3.8.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "openpyxl>=3.1.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0"],
    },
)
