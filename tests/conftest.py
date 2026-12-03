import os
import tempfile

os.environ.setdefault(
    "GUARDRAILS_DB", os.path.join(tempfile.mkdtemp(), "test_decisions.db")
)