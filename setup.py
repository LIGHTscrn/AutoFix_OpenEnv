# AutoFix OpenEnv Package
from setuptools import setup, find_packages

setup(
    name="autofix-openenv",
    version="0.1.0",
    description="AutoFix Agent: An AI-powered autonomous agent environment for solving real-world friction tasks",
    readme="README.md",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pydantic>=2.0.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "openai>=1.0.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0",
        "playwright>=1.40.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "httpx>=0.25.0",
        ],
    },
)
