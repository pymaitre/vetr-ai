Install vetr_ai
===============

Vetr-AI can be installed using ``pip``.
It is **highly recommended** to create a dedicated virtual environment before installing.

Recommended: create and activate a virtual environment
------------------------------------------------------

macOS / Linux
^^^^^^^^^^^^^

.. code-block:: bash

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip

Windows (PowerShell)
^^^^^^^^^^^^^^^^^^^^

.. code-block:: powershell

    py -3 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip

Install vetr_ai (from source, editable mode)
--------------------------------------------

.. code-block:: bash

    git clone git@github.com:pymaitre/vetr-ai.git
    cd vetr-ai
    pip install -e .

If you don't want contribute is it possible to download directly the source from github.

Development
-----------

Pre-commit hooks
^^^^^^^^^^^^^^^^

This library supports pre-commit hook scripts (``pre-commit``). See `pre-commit <https://pre-commit.com/>`_.

.. code-block:: bash

    pip install pre-commit
    pre-commit install
