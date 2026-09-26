# -*- coding: utf-8 -*-
import sys
from pathlib import Path

# pytest 里既能 `import engine/app`, 又让 app.py 里的 `from workbench.backend import engine` 可解析
PROJECT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'workbench' / 'backend'))
