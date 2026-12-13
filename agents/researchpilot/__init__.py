"""The ResearchPilot app, as `adk web` sees it.

`adk web agents` treats every folder inside agents/ as one app. It imports the folder
as a Python package and looks for `agent.root_agent`, so all this file has to do is
load agent.py.
"""

from . import agent  # noqa: F401 - adk web finds root_agent through this import
