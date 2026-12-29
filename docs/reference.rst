Python API reference
====================

These pages use signatures and docstrings from the package. Click an object
to inspect its methods or follow the source link. See the :doc:`API recipes
<api/README>` for complete calls with sample data.

Search and observations
-----------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~biosanas.ArchitectureSearch
   ~biosanas.Evaluation
   ~biosanas.core.Record
   ~biosanas.core.EvaluationArchive
   ~biosanas.core.Budget
   ~biosanas.core.architecture_id

Architectures and training
--------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~biosanas.search_spaces.Layer
   ~biosanas.search_spaces.MLP
   ~biosanas.search_spaces.MLPSearchSpace
   ~biosanas.architectures.TaskConfig
   ~biosanas.architectures.MLPBuilder
   ~biosanas.evaluators.TorchEvaluator
   ~biosanas.metrics.PermetricsAdapter
   ~biosanas.prediction.TorchPredictor

Optimizers and surrogates
-------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~biosanas.optimizers.MealpyAdapter
   ~biosanas.surrogates.GaussianProcessSurrogate
   ~biosanas.surrogates.RandomForestSurrogate

Acquisition and selection
-------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~biosanas.acquisitions.PredictedFitness
   ~biosanas.acquisitions.ExpectedImprovement
   ~biosanas.acquisitions.ProbabilityImprovement
   ~biosanas.acquisitions.LowerConfidenceBound
   ~biosanas.acquisitions.UpperConfidenceBound
   ~biosanas.Candidate
   ~biosanas.strategies.AcquisitionSelection
   ~biosanas.strategies.BestPredicted
   ~biosanas.strategies.MostUncertain
   ~biosanas.strategies.DiverseSelection

Extension contracts
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~biosanas.BaseSearchSpace
   ~biosanas.BaseArchitectureBuilder
   ~biosanas.BaseEvaluator
   ~biosanas.BaseOptimizer
   ~biosanas.BaseSurrogate
   ~biosanas.BaseAcquisition
   ~biosanas.BaseSelectionStrategy
