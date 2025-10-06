<p align="center">
  <!-- Update the path/filename as needed -->
  <img src="media/logo_pink.png" alt="Vetr-AI Logo" width="320">
</p>

<h1 align="center">Vetr-AI</h1>
<p align="center"><em>A python library to process Whole Slide Images </em></p>

---

## Table of Contents
- [Overview](#overview)
- [Modules](#modules)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview
**Vetr-AI** is a Python library for **processing, analyzing, and preparing Whole Slide Images (WSIs)** in **digital pathology**.  
It offers fast I/O, reliable preprocessing utilities, and **YOLO-ready** tissue segmentation, making it a solid foundation for AI workflows on histology slides.

Use it as a **general-purpose WSI toolkit** or as a **modular API** inside research pipelines and applications.

---

## Modules
The main advantage of Vetr-AI lies in its modular architecture, which makes each processing step clear, reusable, and easily customizable.

Every module focuses on a specific task, from data handling to inference and evaluation.
- **vetr_ai.contours**: converts segmentation masks (ground truth or predictions) into GeoJSON format using GeoPandas, enabling visualization in external software such as QuPath.
- **vetr_ai.data_handler**: defines the core dataset structures and classes used throughout the library.
- **vetr_ai.dataHandler**: implements dataset handlers that manage data loading, preprocessing, and organization for different AI models.
- **vetr_ai.evaluator**: provides evaluation utilities to compute segmentation performance metrics (e.g., IoU, Dice coefficient) on whole-slide predictions.
- **vetr_ai.models**: contains model wrappers and utilities for AI-based segmentation; currently supports YOLOv11.
- **vetr_ai.prediction**: includes high-level functions to run inference tile-by-tile across whole slide images efficiently.
- **vetr_ai.tiff_writer**: utilities for writing segmentation results back into .tiff format using OpenSlide and native C++ TIFF bindings.
- **vetr_ai.utils**: miscellaneous helper and utility functions used across the library.

---

## Requirements

---

## Installation

---

## Quick start

---

## Contributing

---

## License

---

## Acknowledgement

---