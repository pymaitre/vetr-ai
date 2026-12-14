<p align="center">
  <img src="media/logo_pink.png" alt="Vetr-AI Logo" width="320"><br>
  <align="center"><em>A python library to process Whole Slide Images </em>
</p>



---

## Table of Contents
- [Overview](#overview)
- [Modules](#modules)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview
**Vetr-AI** is a Python library for **processing, analyzing, and preparing Whole Slide Images (WSIs)** in **digital pathology**.
It offers fast I/O, reliable preprocessing utilities, and **YOLO-ready** tissue segmentation, making it a solid foundation for AI workflows on histology slides.

Use it as a **general-purpose WSI toolkit** or as a **modular API** inside research pipelines and applications.

***Disclaimer***: this is a work in progess, changes to the whole structure can occour in any moment and documentation can still need to be updated.

---

## Modules
The main advantage of Vetr-AI lies in its modular architecture, which makes each processing step clear, reusable, and easily customizable.

Every module focuses on a specific task, from data handling to inference and evaluation.
- **vetr_ai.contours**: converts segmentation masks (ground truth or predictions) into GeoJSON format using GeoPandas, enabling visualization in external software such as QuPath.
- **vetr_ai.data_handler**: defines the core dataset structures and classes used throughout the library.
- **vetr_ai.evaluator**: provides evaluation utilities to compute segmentation performance metrics (e.g., IoU, Dice coefficient) on whole-slide predictions.
- **vetr_ai.prediction**: includes high-level functions to run inference tile-by-tile across whole slide images efficiently.
- **vetr_ai.tiff_writer**: utilities for writing segmentation results back into .tiff format using OpenSlide and native C++ TIFF bindings.
- **vetr_ai.utils**: miscellaneous helper and utility functions used across the library.

Inside each folder you can find the relative readme for further documentation

---

## Requirements

This library has been developed and tested only on Linux systems, if you are on windows use [WSL](https://learn.microsoft.com/it-it/windows/wsl/install)

**Prerequisite (recommended):** Install [OpenSlide](https://openslide.org/).
> - macOS: `brew install openslide`
> - Ubuntu/Debian: `sudo apt install openslide-tools`
> - Python binding: `pip install openslide-python`

Python 3.10 or newer is needed, all the required libraries are listed in `pyproject.toml`

---

## Installation
To make package management easier, we use [uv](https://docs.astral.sh/uv/).

To install it:
```bash
#Make sure to have python already installed
python -m pip install --upgrade pip

pip install uv
```
After you have already installed uv, you can clone this repository and create the [venv](https://www.w3schools.com/python/python_virtualenv.asp)
```bash
# Clone the repository through https or SSH
git clone https://github.com/pymaitre/vetr-ai.git
# Open the repository
cd vetr-ai
uv venv
#--all-groups if you want the developer mode
uv sync --all-groups
```

**Highly recommended**: to compile the documentation locally
```bash
# If you have installed everything on your .venv be sure to have activated it!
# Open docs folder
cd docs
# Compile in html folder
make html
```
Now you can access it by opening on your browser `docs/build/html/index.html`

---

## Quick start
There are two possibilities on how to use this library.

1. Use the main scripts located in `/scripts`. <br>
  This is an example on how to run prediction for a slide
  ```bash
  python src/vetr_ai/scripts/predict.py --yaml conf/inference.yml
  ```

2. Alternatively, if you have good programming skills, you can use this library as API for your projects.


---

## Contributing
You can run the test suite with:

```bash
pytest
```
We welcome contributions :)
- Open an issue for bug reports, feature requests, or discussions.
- Submit a pull request if you’d like to propose changes or improvements.

Please follow existing coding style and include tests for new features when possible.

Before opening a PR be careful to don't change the already existent default config files, and useless file (e.g. `.DS_Store`)

---

## Citation
If you use Vetr-AI in your research, please cite:

> G. Palazzo, G. Ricciardi, M. G. Ubeira-Gabellini, et al.
> **Vetr-AI: A unified framework for model-agnostic whole-slide image analysis.**
> *Physica Medica* 153 (2027) 107355. https://doi.org/10.1016/j.ejmp.2026.107355

```bibtex
@article{palazzo2027vetrai,
  title     = {{Vetr-AI}: A unified framework for model-agnostic whole-slide image analysis},
  author    = {Palazzo, Gabriele and Ricciardi, Giuseppe and Ubeira-Gabellini, Maria Giulia and Scarf{\`o}, Federico and Doglioni, Claudio and Fiorino, Claudio},
  journal   = {Physica Medica},
  volume    = {153},
  pages     = {107355},
  year      = {2027},
  issn      = {1120-1797},
  doi       = {10.1016/j.ejmp.2026.107355},
  url       = {https://doi.org/10.1016/j.ejmp.2026.107355},
  publisher = {Elsevier}
}
```

---

## Acknowledgement

This library has been developed by MP-DREAM GROUP, San Raffaele Hospital.

Main contributors are [Gabriele Palazzo](https://github.com/GabrielePalazzo) and [Giuseppe Ricciardi](https://github.com/GRicciardi00).
