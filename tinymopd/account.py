"""Read-only Modal authentication. This module never starts an app."""

import asyncio
import os
import stat
from pathlib import Path

from dotenv import dotenv_values

SERVER = "https://api.modal.com"


def credentials(path: Path) -> tuple[str, str]:
    """Read the two local tokens without shell evaluation, interpolation or logging."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Use an owner-only regular .env file with permissions 600")
        values = dotenv_values(stream=stream, interpolate=False)
    identifier = values.get("MODAL_TOKEN_ID")
    secret = values.get("MODAL_TOKEN_SECRET")
    if not identifier or not secret or any(c.isspace() for c in identifier + secret):
        raise ValueError("Provide both Modal token fields without whitespace")
    return identifier, secret


async def verify(path: Path) -> None:
    """Use the SDK handshake only. Never send the keys to a configured third-party host."""
    import modal

    try:
        async with asyncio.timeout(12):
            await modal.Client.verify.aio(SERVER, credentials(path))
    except modal.exception.AuthError:
        raise SystemExit("Modal rejected authentication. Check the token in .env.") from None
    except (modal.exception.ConnectionError, TimeoutError, ConnectionError):
        raise SystemExit("Modal connection failed. Token validity is unknown.") from None
    print("Modal accepted the local credentials. No app was started.")
