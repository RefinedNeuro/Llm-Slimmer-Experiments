from pathlib import Path

from setuptools import find_packages, setup


README = Path(__file__).with_name("README.md").read_text(encoding="utf-8")

setup(
    name="llm-slim",
    version="0.1.0",
    description="Use-case-targeted post-training LLM compression: layer removal + head pruning + LASER.",
    long_description=README,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1",
        "transformers>=4.45",
        "accelerate>=0.30",
        "safetensors>=0.4",
        "tqdm",
        "rouge-score",
        "numpy",
    ],
    extras_require={
        "4bit": ["bitsandbytes"],
        "bench": ["human-eval"],
        "dev": ["bitsandbytes", "human-eval"],
    },
    entry_points={"console_scripts": [
        "llm-slim=llm_slim.cli:main",
        "llm-slim-gguf=llm_slim.gguf_export:main",
    ]},
    python_requires=">=3.10",
)
