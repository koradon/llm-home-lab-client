# Write a random node token to ~/.config/llm-home-lab-client/node.token, unless one is there.
node-token:
    #!/usr/bin/env bash
    set -euo pipefail
    umask 077
    file="$HOME/.config/llm-home-lab-client/node.token"
    mkdir -p "${file%/*}"
    # Made before the file is opened: a failing openssl then leaves no empty file to block a rerun.
    token="$(openssl rand -hex 32)"
    set -o noclobber
    printf '%s\n' "$token" > "$file"
    echo "Wrote $file"
