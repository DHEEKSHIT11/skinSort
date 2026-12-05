"""Admin commands for Firebase accounts: who is a dermatologist.

Patients register themselves in the app. Doctors never can: an admin creates the account in the
Firebase console (Authentication -> Users -> Add user) and then marks it here:

    python -m src.serving.admin make-doctor doctor@example.com
    python -m src.serving.admin remove-doctor doctor@example.com
    python -m src.serving.admin show doctor@example.com

Runs with your own Google login (`gcloud auth application-default login`) and the project in
FIREBASE_PROJECT_ID (or --project). The doctor must sign in again for the change to apply.
"""
import argparse
import os
import sys
from typing import Any, Dict, Optional

from src.serving.identity import DOCTOR


def set_doctor(auth, email: str, is_doctor: bool) -> Dict[str, Any]:
    """Add or remove role=doctor on the account's custom claims, keeping any other claims."""
    user = auth.get_user_by_email(email)
    claims = dict(user.custom_claims or {})
    if is_doctor:
        claims["role"] = DOCTOR
    else:
        claims.pop("role", None)
    auth.set_custom_user_claims(user.uid, claims or None)
    return {"uid": user.uid, "email": email, "claims": claims}


def describe(auth, email: str) -> Dict[str, Any]:
    user = auth.get_user_by_email(email)
    claims = user.custom_claims or {}
    return {"uid": user.uid, "email": user.email, "email_verified": user.email_verified,
            "disabled": user.disabled, "role": DOCTOR if claims.get("role") == DOCTOR else "patient"}


def main(argv: Optional[list] = None, auth=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["make-doctor", "remove-doctor", "show"])
    parser.add_argument("email")
    parser.add_argument("--project", default=os.environ.get("FIREBASE_PROJECT_ID"))
    args = parser.parse_args(argv)
    if auth is None:
        if not args.project:
            parser.error("set FIREBASE_PROJECT_ID or pass --project")
        os.environ["FIREBASE_PROJECT_ID"] = args.project
        from firebase_admin import auth as firebase_auth

        from src.serving.identity import firebase_app
        firebase_app()
        auth = firebase_auth
    if args.command == "show":
        print(describe(auth, args.email))
    else:
        result = set_doctor(auth, args.email, args.command == "make-doctor")
        print(f"{args.email}: role is now {'doctor' if args.command == 'make-doctor' else 'patient'} "
              f"(uid {result['uid']}). They must sign in again for it to apply.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
