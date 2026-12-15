#!/usr/bin/env python3
"""
LookIn - Server startup script with configurable port and auto-selection
"""

import argparse
import os
import socket
import sys
from contextlib import closing

from api.env import getenv
from api.retrieval_trace import VERBOSE_ENV


def find_free_port(start_port=8000, max_attempts=100):
    """Find the next available port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            try:
                sock.bind(('', port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Could not find an available port after checking {max_attempts} ports starting from {start_port}")


def parse_args(argv=None):
    """
    Parse the server's flags, and apply --verbose to the environment.

    Separate from main() so the flags can be checked without binding a port.

    --verbose is applied as LOOKIN_VERBOSE rather than as a module global
    here because uvicorn --reload re-imports api.main:app in a child process: a
    global set in this process would be discarded, while the environment is
    inherited. Leaving the variable alone when the flag is absent also keeps a
    pre-set LOOKIN_VERBOSE=1 (or the deprecated TENSOR_SERVE_VERBOSE=1) working.
    """
    parser = argparse.ArgumentParser(description='Start the LookIn server')
    parser.add_argument(
        '--port', '-p',
        type=int,
        default=int(getenv('LOOKIN_PORT', 'TENSOR_PORT', default='8000')),
        help='Port to run the server on (default: 8000 or LOOKIN_PORT env var)'
    )
    parser.add_argument(
        '--host',
        default=getenv('LOOKIN_HOST', 'TENSOR_HOST', default='0.0.0.0'),
        help='Host to bind to (default: 0.0.0.0 or LOOKIN_HOST env var)'
    )
    parser.add_argument(
        '--auto-port',
        action='store_true',
        default=getenv('LOOKIN_AUTO_PORT', 'TENSOR_AUTO_PORT', default='').lower() == 'true',
        help='Automatically find an available port if the specified port is in use'
    )
    parser.add_argument(
        '--reload',
        action='store_true',
        help='Enable auto-reload for development'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Log each retrieval step to the console (sets LOOKIN_VERBOSE=1)'
    )

    args = parser.parse_args(argv)

    if args.verbose:
        os.environ[VERBOSE_ENV] = "1"

    return args


def main():
    args = parse_args()

    # Determine the port to use
    port = args.port
    if args.auto_port:
        try:
            # Check if the requested port is available
            with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
                sock.bind(('', port))
            print(f"Port {port} is available.")
        except OSError:
            print(f"Port {port} is in use. Finding an available port...")
            try:
                port = find_free_port(port + 1)
                print(f"Using port {port} instead.")
            except RuntimeError as e:
                print(f"Error: {e}")
                sys.exit(1)
    else:
        # Check if port is available without auto-selection
        try:
            with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
                sock.bind(('', port))
        except OSError:
            print(f"Error: Port {port} is already in use. Use --auto-port to automatically find an available port.")
            sys.exit(1)

    # Import uvicorn here to avoid import errors if not installed
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn is not installed. Please run 'pip install uvicorn' first.")
        sys.exit(1)

    print(f"Starting LookIn on {args.host}:{port}")
    print(f"Open http://localhost:{port} in your browser")
    print(f"API docs available at http://localhost:{port}/docs")

    # Start the server
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
