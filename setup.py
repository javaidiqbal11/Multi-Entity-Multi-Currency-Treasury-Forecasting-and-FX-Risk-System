from setuptools import setup, find_packages

setup(
    name="treasury-forecasting",
    version="1.0.0",
    description="Multi-Entity Multi-Currency Treasury Forecasting & FX Risk System",
    author="Treasury ML Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.2.0",
        "statsmodels>=0.14.0",
        "xgboost>=1.7.0",
        "lightgbm>=3.3.0",
        "yfinance>=0.2.0",
        "fastapi>=0.100.0",
        "uvicorn>=0.22.0",
        "streamlit>=1.25.0",
        "plotly>=5.15.0",
        "joblib>=1.3.0",
        "pyyaml>=6.0",
        "pydantic>=2.0.0",
        "loguru>=0.7.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "httpx>=0.24.0"],
        "prophet": ["prophet>=1.1.0"],
    },
)
