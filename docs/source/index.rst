.. srmip documentation master file, created by
   sphinx-quickstart on Thu Apr  6 15:54:29 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. title::
   VetrAI

Welcome to VetrAI documentation!
=================================
**Vetr-AI** is a Python library for processing, analyzing, and preparing **Whole Slide Images** (WSIs) in digital pathology.
It offers fast I/O, reliable preprocessing utilities, and YOLO-ready tissue segmentation, making it a solid foundation for AI workflows on histology slides.

.. attention::

This project is a work in progress: the overall structure may change at any time, and parts of the documentation may still require updates.

Getting started
---------------

1. **Installation**: Explore the :doc:`/getting-started/index` section for installing the library.

2. **Tutorials**: Explore the :doc:`/tutorials/index` section for tutorials.

.. toctree::
   :maxdepth: 2
   :caption: Installation:

   getting-started/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials:

   tutorials/index

.. toctree::
   :maxdepth: 4
   :caption: Modules

   vetr_ai.contours
   vetr_ai.dataHandler
   vetr_ai.data_handler
   vetr_ai.dataset
   vetr_ai.evaluator
   vetr_ai.models
   vetr_ai.prediction
   vetr_ai.tiff_writer
   vetr_ai.utils

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
