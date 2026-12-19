"""Release only the R2 assignment identified by the staged plan."""
import hashlib
from pathlib import Path
from colab_cli.commands import session

name = 'atlus-v2-r2-' + hashlib.sha256(Path('/job/plan.json').read_bytes()).hexdigest()[:12]
session.stop(session=name)
