{{ name | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :inherited-members:
{% if module == "biosanas.acquisitions" or name == "BaseAcquisition" %}   :special-members: __call__
{% endif %}
