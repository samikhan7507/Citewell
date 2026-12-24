"""
Verify a Google Sign-In credential (an ID token) on the server.

The browser gets the credential from Google's own button and posts it here. We never trust
it blindly: Google's tokeninfo endpoint validates the signature and expiry, and we then check
that it was issued for OUR client id and that the email is verified.
"""

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
_ISSUERS = ("accounts.google.com", "https://accounts.google.com")


class GoogleAuthError(ValueError):
    """The credential could not be verified. The message is safe to show to users."""


@dataclass
class GoogleIdentity:
    email: str
    name: str
    picture: str


def fetch_tokeninfo(credential: str, timeout: float = 8.0) -> dict:
    url = f"{TOKENINFO_URL}?{urllib.parse.urlencode({'id_token': credential})}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise GoogleAuthError("Google rejected this sign-in. Please try again.") from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise GoogleAuthError("Could not reach Google to verify the sign-in. Please try again.") from exc


def verify_google_credential(credential: str, client_id: str, fetch=fetch_tokeninfo) -> GoogleIdentity:
    if not client_id:
        raise GoogleAuthError("Google sign-in is not configured on this server.")
    if not credential or len(credential) > 4096:
        raise GoogleAuthError("The Google sign-in was not valid.")

    info = fetch(credential)
    if info.get("aud") != client_id:
        raise GoogleAuthError("This Google sign-in was issued for a different app.")
    if info.get("iss") not in _ISSUERS:
        raise GoogleAuthError("The Google sign-in was not valid.")
    try:
        if int(info.get("exp", 0)) < time.time():
            raise GoogleAuthError("The Google sign-in has expired. Please try again.")
    except (TypeError, ValueError) as exc:
        raise GoogleAuthError("The Google sign-in was not valid.") from exc
    if str(info.get("email_verified", "")).lower() != "true":
        raise GoogleAuthError("Your Google email address is not verified.")

    email: Optional[str] = (info.get("email") or "").strip().lower()
    if not email:
        raise GoogleAuthError("Google did not share an email address.")
    return GoogleIdentity(email=email, name=(info.get("name") or email.split("@")[0])[:80], picture=info.get("picture") or "")
