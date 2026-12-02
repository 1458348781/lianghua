"""Paths are built atomically with events so their versions cannot diverge."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.build_event_table import main

if __name__ == '__main__':
    main()
