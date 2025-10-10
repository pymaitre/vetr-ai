Install vetr_ai
===============

Vetr-AI can be installed using the ``uv`` library.

.. code-block:: bash

    #Make sure to have python already installed
    python -m pip install --upgrade pip

    pip install uv

It is **highly recommended** to create a dedicated virtual environment before installing.

Install vetr_ai (from source, editable mode)
--------------------------------------------

.. code-block:: bash

    # Clone the repository or download it
    git clone git@github.com:pymaitre/vetr-ai.git
    # Open the repository
    cd vetr-ai
    uv venv
    #--all-groups if you want the developer mode
    uv sync --all-groups

If you don't want contribute is it possible to download directly the source from github.

Development
-----------

Pre-commit hooks
^^^^^^^^^^^^^^^^

This library supports pre-commit hook scripts (``pre-commit``). See `pre-commit <https://pre-commit.com/>`_.

.. code-block:: bash

    pip install pre-commit
    pre-commit install
