.. title::
   Using Vetr-AI to Segment Tissue with YOLO11

Using Vetr-AI to Segment Tissue with YOLO11
===========================================

This guide shows how to prepare your dataset, train a model, and perform inference and evaluation using **Vetr-AI** with **YOLO11** for tissue segmentation.

Prepare the dataset
-------------------

**Vetr-AI** currently supports two dataset folder structures: **HsrDataset** and **PandaDataset**.

HsrDataset structure
^^^^^^^^^^^^^^^^^^^^

This dataset format uses labels stored in ``.geojson`` files.

Example folder layout:

.. code-block:: text

   project_folder/
      train_images/
         image1.tiff
         image2.tiff
      train_labels/
         image1.geojson
         image2.geojson
      valid_train.csv

The ``valid_train.csv`` file must contain the list of all patients in the following format:

.. code-block:: text

   image_id,data_provider
   image1,hsr
   image2,hsr

PandaDataset structure
^^^^^^^^^^^^^^^^^^^^^^

This dataset format follows the **PANDA Challenge** structure,
where segmentation labels are provided as ``.tiff`` masks.

Example folder layout:

.. code-block:: text

   project_folder/
      train_images/
         image1.tiff
         image2.tiff
      train_label_masks/
         image1_mask.tiff
         image2_mask.tiff

Validate the dataset
--------------------

You can validate your dataset and separate valid from invalid samples using the ``validate_dataset.py`` script.
Provide the path to the dataset CSV file that lists all patients:

.. code-block:: bash

   python src/vetr_ai/scripts/validate_dataset.py --dataset-path "path/to/dataset.csv"

Preprocess the dataset
----------------------

After validation, a **preprocessing step** is required to perform tiling and rescaling of the slides.

.. attention::

   Before running the preprocessing, update the YAML configuration file as needed.
   For contributors, it is **highly recommended** to copy the ``conf`` folder to a separate location
   and modify configuration files there to avoid committing personal settings.

Run ``preprocess.py``:

.. code-block:: bash

   python src/vetr_ai/scripts/preprocess.py --yaml "conf/conf_dataHandler.yml"

.. attention::

   To look at what each parameter defined in ``conf_dataHandler.yml`` please check the ``readme.md`` in ``src/vetr_ai/scripts/readme.md``.

Run training
------------

Once preprocessing is complete, you can start training a **YOLO11** model using the ``train_yolo.py`` script:

.. code-block:: bash

   python src/vetr_ai/scripts/train_yolo.py --yaml "conf/conf_trainYOLO.yml"

Run inference
-------------

After training, perform inference on new data using the ``predict.py`` script.
The output will be a segmentation mask in **.geojson** format:

.. code-block:: bash

   python src/vetr_ai/scripts/predict.py --yaml "conf/inference.yml"

Run evaluation
--------------

To assess your model’s performance, run an evaluation based on **IoU** and **Dice** scores.
Currently, only **.tiff** ground truth label files are supported.

.. code-block:: bash

   python src/vetr_ai/scripts/evaluate_model.py --yaml "conf/conf_evaluator.yml"
