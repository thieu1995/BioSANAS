BioSANAS
========

**Bio-inspired Surrogate-Assisted Neural Architecture Search**

How many networks can you afford to train? Give BioSANAS a fixed number of
attempts and a validation metric. A surrogate can screen many more candidates
before you spend another attempt. The winning model always comes from a real
evaluation.

Install the library with Python 3.10 or newer and run the :doc:`tutorial`.

.. code-block:: console

   $ python -m pip install biosanas

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Goal
     - Start here
   * - Train a first model
     - :doc:`Binary classification <auto_examples/classification>` or
       :doc:`regression <auto_examples/regression>`
   * - Choose a search method
     - :doc:`Compare four workflows <auto_examples/compare>` with the same training budget
   * - Understand a decision
     - :doc:`Inspect predictions and rankings <auto_examples/model_management>`
   * - Implement a new component
     - :doc:`Extension guide <extensions>` and :doc:`reference`

.. toctree::
   :maxdepth: 1
   :caption: User guide

   README
   tutorial
   method
   experiments
   extensions

.. toctree::
   :maxdepth: 1
   :caption: Examples and recipes

   auto_examples/index
   api/README
   api/search
   api/architectures
   api/evaluation
   api/optimization
   api/selection

.. toctree::
   :maxdepth: 2
   :caption: Developer reference

   reference
   changelog
   Source code <https://github.com/thieu1995/BioSANAS>
   Report an issue <https://github.com/thieu1995/BioSANAS/issues>
