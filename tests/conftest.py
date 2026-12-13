import os
import tempfile
from pathlib import Path

# Tests use their own secret so they never depend on (or leak) the real .env value.
os.environ.setdefault(
    "SECRET_KEY",
    "test-secret-key-for-pytest-only-0123456789abcdef"
)

# Tests must never touch the real database, whatever DATABASE_URL says in .env or the shell.
# (Individual tests create their own in-memory databases; subprocess tests pass their own URL explicitly.)
os.environ["DATABASE_URL"] = "sqlite:///" + (Path(tempfile.gettempdir()) / "rescuemesh_pytest_unused.db").as_posix()
