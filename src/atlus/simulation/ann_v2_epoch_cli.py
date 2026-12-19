"""One Colab CLI process keeps the project sign-in for the lifetime of this job."""

import json
from pathlib import Path
from colab_cli.cli import app
from colab_cli.commands import files, execution, session

folder = Path("/job")
name = "atlus-v2-epoch01"
if __name__ == "__main__":
    status = app(args=["new", "--gpu", "T4", "--session", name], standalone_mode=False)
    if status:
        raise SystemExit(status)
    try:
        for file in json.loads((folder / "parts.json").read_text()):
            files.upload(session=name, local_path=str(folder / file), remote_path=file)
        execution.exec_command(session=name, file=str(folder / "remote.py"), timeout=480)
    finally:
        session.stop(session=name)
