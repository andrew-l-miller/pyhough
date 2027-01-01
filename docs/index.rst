pyhough
========

pyhough searches for continuous gravitational waves in spectrograms.
It uses the frequency-Hough transform to count how many peaks follow
a given frequency track. The generalized transform also handles curved
tracks from sources such as newborn neutron stars and inspiraling binaries.

.. code-block:: console

   $ pip install pyhough

:doc:`Find a continuous wave in noise <example>` with a simulated spectrogram.

Citing pyhough
--------------

Please cite the `software on Zenodo <https://doi.org/10.5281/zenodo.15512454>`_
and the papers relevant to your search.

* `Astone et al. (2014) <https://doi.org/10.1103/PhysRevD.90.042002>`_ — all-sky frequency-Hough searches
* `Miller et al. (2018) <https://doi.org/10.1103/PhysRevD.98.102004>`_ — generalized frequency-Hough searches for newborn neutron stars
* `Miller et al. (2021) <https://doi.org/10.1016/j.dark.2021.100836>`_ — planetary-mass primordial black hole binaries
* `Miller et al. (2024) <https://doi.org/10.1103/PhysRevD.110.082004>`_ — inspiraling ultracompact binaries in LIGO O3a data

Used in
-------

The Gravitational Wave Open Data Workshop uses pyhough in its
`continuous-wave search tutorial <https://github.com/gw-odw/odw/blob/main/Extension_topics/Tuto_A.3_Continuous_Wave_Searches.ipynb>`_.

.. toctree::
   :hidden:

   Example <example>
   api
   Tutorials <https://github.com/andrew-l-miller/pyhough/tree/main/tutorials>

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api
   example
   variable_fft_gfh
