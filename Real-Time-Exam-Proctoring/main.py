"""Command-line entry point.

    python main.py setup                 create .env with fresh secrets and the database
    python main.py create-admin          create an administrator account (prompts for details)
    python main.py seed-demo             add a sample exam with questions
    python main.py api                   run the FastAPI backend
    python main.py student               run the student Streamlit app (port 8501)
    python main.py admin                 run the admin Streamlit app (port 8502)
    python main.py retention             apply the data retention policy now
"""
from __future__ import annotations

import argparse
import getpass
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cmd_setup(_args) -> None:
    env_path = ROOT / ".env"
    if env_path.exists():
        print(".env already exists; leaving it unchanged.")
    else:
        from cryptography.fernet import Fernet

        template = (ROOT / ".env.example").read_text()
        content = template.replace("SECRET_KEY=\n", f"SECRET_KEY={secrets.token_urlsafe(48)}\n").replace(
            "ENCRYPTION_KEY=\n", f"ENCRYPTION_KEY={Fernet.generate_key().decode()}\n"
        )
        env_path.write_text(content)
        print("Created .env with new SECRET_KEY and ENCRYPTION_KEY. Back up ENCRYPTION_KEY securely:")
        print("losing it makes stored face profiles and evidence unreadable.")
    # Import after .env exists so settings pick up the new values.
    from config import get_settings

    get_settings.cache_clear()
    from config import settings
    from src.database.base import create_all

    settings.ensure_directories()
    create_all()
    print("Database ready.")
    print("Next: python scripts/download_models.py, then python main.py create-admin")


def cmd_create_admin(args) -> None:
    from backend.services.auth_service import create_admin
    from backend.services.errors import ServiceError
    from src.database.base import SessionLocal, create_all

    create_all()
    username = args.username or input("Username: ").strip()
    email = args.email or input("Email: ").strip()
    full_name = args.full_name or input("Full name: ").strip()
    password = getpass.getpass("Password (min 10 chars, letters and numbers): ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    with SessionLocal() as db:
        try:
            admin = create_admin(db, username, email, password, full_name, superuser=True)
        except ServiceError as exc:
            sys.exit(exc.detail)
    print(f"Administrator '{admin.username}' created.")


def cmd_seed_demo(_args) -> None:
    from scripts.seed_demo import seed

    seed()


def _streamlit(script: str, port: int) -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / script),
                    "--server.port", str(port), "--server.headless", "true"], check=False)


def cmd_api(args) -> None:
    import uvicorn

    from config import settings

    uvicorn.run("backend.main:create_app", factory=True, host=settings.API_HOST, port=settings.API_PORT,
                reload=args.reload, ws_max_size=8 * 1024 * 1024)


def cmd_retention(_args) -> None:
    from backend.services.retention_service import apply_retention_policy
    from src.database.base import SessionLocal

    with SessionLocal() as db:
        print(apply_retention_policy(db).model_dump())


def main() -> None:
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description="Real-Time Exam Proctoring System")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup").set_defaults(func=cmd_setup)
    admin = sub.add_parser("create-admin")
    admin.add_argument("--username")
    admin.add_argument("--email")
    admin.add_argument("--full-name")
    admin.set_defaults(func=cmd_create_admin)
    sub.add_parser("seed-demo").set_defaults(func=cmd_seed_demo)
    api = sub.add_parser("api")
    api.add_argument("--reload", action="store_true")
    api.set_defaults(func=cmd_api)
    sub.add_parser("student").set_defaults(func=lambda a: _streamlit("student_dashboard.py", 8501))
    sub.add_parser("admin").set_defaults(func=lambda a: _streamlit("admin_dashboard.py", 8502))
    sub.add_parser("retention").set_defaults(func=cmd_retention)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
