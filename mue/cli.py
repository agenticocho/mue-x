"""MUE-X Standalone CLI — No Claude Code required.

Usage:
    python -m mue              # Interactive REPL
    python -m mue status       # Agent state snapshot
    python -m mue evolve       # Force one evolution cycle
    python -m mue mine "query" # GitHub absorption
    python -m mue reflect      # Self-reflection
    python -m mue serve        # Start API server
"""

import os
import sys
import json
import secrets
import argparse
from pathlib import Path


def get_agent():
    from mue.evo.core import MueAgent
    work_dir = Path(__file__).resolve().parent
    return MueAgent(str(work_dir))


def cmd_status():
    agent = get_agent()
    state = agent.state
    print(json.dumps(state, indent=2, default=str))


def cmd_evolve():
    agent = get_agent()
    result = agent.chat("/mue evolve")
    print(result.get("response", "Evolution complete"))


def cmd_mine(query: str):
    agent = get_agent()
    result = agent._handle_mine_command(query)
    print(json.dumps(result, indent=2, default=str))


def cmd_reflect():
    agent = get_agent()
    result = agent._handle_reflect_command()
    print(result.get("response", "Reflection complete"))


def cmd_gc_backups(keep: int | None = None, max_age_days: int | None = None):
    """Prune accumulated gene backups. Lightweight: only needs a Genome."""
    import os
    from mue.evo.dna.genome import Genome
    work_dir = Path(__file__).resolve().parent
    if keep is None:
        try:
            keep = int(os.environ.get("MUE_BACKUP_KEEP", "5"))
        except ValueError:
            keep = 5
    if max_age_days is None:
        try:
            max_age_days = int(os.environ.get("MUE_BACKUP_MAX_AGE_DAYS", "30"))
        except ValueError:
            max_age_days = 30
    removed = Genome(work_dir).gc_backups(keep_per_gene=keep, max_age_days=max_age_days)
    print(f"gc-backups: removed {removed} backup file(s) "
          f"(keep_per_gene={keep}, max_age_days={max_age_days})")


def cmd_serve(host: str = "127.0.0.1", port: int = 8791):
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required for API mode.")
        print("Install with: pip install fastapi uvicorn")
        sys.exit(1)
    token = os.environ.get("MUE_API_TOKEN")
    if not token:
        token = secrets.token_urlsafe(24)
        print(f" MUE-X API token (generated): {token}")
        print(" Use header: Authorization: Bearer <token>")
    try:
        from mue.api import create_app
        app = create_app(token=token)
    except ImportError as e:
        print(f"FastAPI is required for API mode: {e}")
        print("Install with: pip install fastapi uvicorn")
        sys.exit(1)
    print(f" MUE-X API: http://{host}:{port}")
    print(f" Docs: http://{host}:{port}/api/docs")
    uvicorn.run(app, host=host, port=port, reload=False)


def cmd_interactive():
    agent = get_agent()
    print(" MUE-X Standalone CLI")
    print(" Type /help for commands, /quit to exit")
    print()

    while True:
        try:
            msg = input("mue> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nQuitting. State preserved.")
            break

        if not msg:
            continue
        if msg in ("/quit", "/exit", "/q"):
            print("Quitting. State preserved.")
            break
        if msg == "/help":
            print("Commands: /status, /evolve, /mine <q>, /reflect, /genes, /atouts, /quit")
            continue
        if msg == "/status":
            cmd_status()
            continue
        if msg == "/evolve":
            cmd_evolve()
            continue
        if msg.startswith("/mine"):
            query = msg[6:].strip() or "AI agent patterns"
            cmd_mine(query)
            continue
        if msg == "/reflect":
            cmd_reflect()
            continue
        if msg == "/genes":
            agent = get_agent()
            for g in agent.state.get("genes", []):
                print(f"  {g.get('name', '?')} — fitness: {g.get('fitness', 0):.2f}")
            continue
        if msg == "/atouts":
            agent = get_agent()
            for a in agent.state.get("atouts", []):
                print(f"  {a.get('name', '?')} — {a.get('source', '?')}")
            continue

        result = agent.chat(msg)
        print(result.get("response", "(no response)"))


def main():
    parser = argparse.ArgumentParser(description="MUE-X Self-Evolving Agent")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="Show agent state")
    sub.add_parser("evolve", help="Force evolution cycle")
    sub.add_parser("reflect", help="Self-reflection")
    sub.add_parser("serve", help="Start API server")
    mine_p = sub.add_parser("mine", help="GitHub absorption")
    mine_p.add_argument("query", nargs="?", default="AI agent patterns")
    gc_p = sub.add_parser("gc-backups", help="Prune accumulated gene backups")
    gc_p.add_argument("--keep", type=int, default=None,
                      help="Backups to keep per gene (default env/5)")
    gc_p.add_argument("--max-age-days", type=int, default=None,
                      help="Delete backups older than this many days (default env/30)")

    args = parser.parse_args()

    if args.command == "status":
        cmd_status()
    elif args.command == "evolve":
        cmd_evolve()
    elif args.command == "mine":
        cmd_mine(args.query)
    elif args.command == "reflect":
        cmd_reflect()
    elif args.command == "serve":
        cmd_serve()
    elif args.command == "gc-backups":
        cmd_gc_backups(keep=args.keep, max_age_days=args.max_age_days)
    else:
        cmd_interactive()


if __name__ == "__main__":
    main()
