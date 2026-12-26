import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "pyhough"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "myst_nb"]
autodoc_default_options = {"members": True, "undoc-members": True}
autodoc_mock_imports = ["matplotlib", "mpl_toolkits", "numba", "numpy", "pyfstat", "scipy"]
autodoc_typehints = "none"
napoleon_use_param = False
napoleon_use_rtype = False
toc_object_entries = False
nitpick_ignore = [("py:class", "numpy.ndarray")]

myst_enable_extensions = ["dollarmath"]
nb_execution_mode = "off"
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]
html_theme = "furo"
html_title = project
