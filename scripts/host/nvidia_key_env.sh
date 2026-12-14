#!/usr/bin/env bash
# Source this file before `docker run` to export NVIDIA_API_KEY from MAIN/.env.
# It reads ONLY the single line for the exact variable name NVIDIA_API_KEY
# (optionally prefixed with `export `, optionally quoted), never sources the
# env file, and prints only the variable name and whether it is set.
# Usage: . scripts/host/nvidia_key_env.sh
# Override the env file for tests with NVIDIA_KEY_ENV_FILE=/path/to/.env.

_nvidia_key_env_file="${NVIDIA_KEY_ENV_FILE:-}"
if [ -z "$_nvidia_key_env_file" ]; then
    if [ -n "${BASH_SOURCE[0]:-}" ]; then
        _nvidia_key_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    else
        _nvidia_key_env_dir="$(pwd)"
    fi
    _nvidia_key_env_file="$_nvidia_key_env_dir/.env"
fi

_nvidia_key_env_value=""
if [ -r "$_nvidia_key_env_file" ]; then
    _nvidia_key_env_line="$(grep -E '^[[:space:]]*(export[[:space:]]+)?NVIDIA_API_KEY=' "$_nvidia_key_env_file" | head -n 1 || true)"
    if [ -n "$_nvidia_key_env_line" ]; then
        _nvidia_key_env_value="${_nvidia_key_env_line#*=}"
        # Strip CR, surrounding whitespace, and optional matching quotes.
        _nvidia_key_env_value="${_nvidia_key_env_value%$'\r'}"
        _nvidia_key_env_value="${_nvidia_key_env_value#"${_nvidia_key_env_value%%[![:space:]]*}"}"
        _nvidia_key_env_value="${_nvidia_key_env_value%"${_nvidia_key_env_value##*[![:space:]]}"}"
        case "$_nvidia_key_env_value" in
            \"*\") _nvidia_key_env_value="${_nvidia_key_env_value#\"}"; _nvidia_key_env_value="${_nvidia_key_env_value%\"}" ;;
            \'*\') _nvidia_key_env_value="${_nvidia_key_env_value#\'}"; _nvidia_key_env_value="${_nvidia_key_env_value%\'}" ;;
        esac
    fi
fi

if [ -n "$_nvidia_key_env_value" ]; then
    export NVIDIA_API_KEY="$_nvidia_key_env_value"
    printf 'NVIDIA_API_KEY: set\n'
else
    unset NVIDIA_API_KEY
    printf 'NVIDIA_API_KEY: unset\n'
fi

unset _nvidia_key_env_file _nvidia_key_env_dir _nvidia_key_env_line _nvidia_key_env_value
