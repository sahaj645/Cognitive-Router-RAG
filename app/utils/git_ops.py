"""Git operations for committing and pushing changes.

Implements graceful error handling without raising exceptions.
"""

import logging
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)


def git_commit_and_push(message: str) -> None:
    """Execute git add, commit, and push in sequence.

    All failures are logged but not raised — ensures graceful degradation
    in environments without git configuration.

    Args:
        message: Commit message string.
    """
    commands = [
        (["git", "add", "."], "git add"),
        (["git", "commit", "-m", message], "git commit"),
        (["git", "push", "origin", "main"], "git push"),
    ]

    for cmd, name in commands:
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
            logger.info("%s succeeded", name)
        except subprocess.CalledProcessError as e:
            logger.error("%s failed: %s", name, e.stderr)
        except subprocess.TimeoutExpired:
            logger.error("%s timed out after 30 seconds", name)
        except FileNotFoundError:
            logger.error("%s not found on system", name)
        except Exception as e:
            logger.error("%s error: %s", name, e)
