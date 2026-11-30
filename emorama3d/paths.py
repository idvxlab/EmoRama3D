"""Read persisted/configured paths with either platform's separators."""
import os
from pathlib import Path, PureWindowsPath


def portable_path(value):
    text = os.fspath(value).replace('\\', '/')
    if os.name != 'nt' and PureWindowsPath(text).drive:
        raise ValueError(
            f'Windows drive/UNC path cannot be used on this system: {value!s}. '
            'Use a relative path or the current project path; regenerate copied run plans.'
        )
    return Path(text)
