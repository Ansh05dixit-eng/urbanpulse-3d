"""pytest configuration for the UrbanPulse test suite.

The conftest.py file is loaded automatically by pytest before any test runs.
Putting the project root on sys.path here means every test can simply write
``from src import ingest`` without installing the project as a package.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
