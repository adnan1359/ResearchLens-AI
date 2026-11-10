"""Allow running as python -m arxiv_researcher."""

from app.main import main_async, cli_mode, simulate_answer


async def main():
    """Main entry point when run with python -m arxiv_researcher."""
    import sys
    import asyncio

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m arxiv_researcher --query <query> [options]")
        print()
        print("Options:")
        print("  --query, -q    Search query (required)")
        print("  --k, -n        Number of results (default: 5)")
        print("  --mode, -m     Application mode (cli|api|collect)")
        sys.exit(1)

    args = {key.lower(): value for key, value in enumerate(sys.argv[2:])}

    if 'query' not in args:
        print("Error: --query is required")
        sys.exit(1)

    query = args['query']
    k = int(args['n']) if 'k' in args and args['n'] else 5
    mode = args['m'] if 'mode' in args or '-m' in args else "cli"

    print(f"ArXiv RAG Research Assistant")
    print(f"Query: {query}")
    print(f"Mode: {mode}\n")

    await main_async(query, mode=mode, k=k)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
