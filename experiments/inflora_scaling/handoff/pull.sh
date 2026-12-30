#!/usr/bin/env bash
# Pull the source machine's read-only b861352 handoff via SSH or its local filesystem.
# Usage and destination layout: docs/motivation/handoff/README.md
set -euo pipefail
umask 077

fail() { printf '%s\n' "$*" >&2; exit 1; }
(( $# >= 3 )) || fail "Usage: bash $0 SSH_ALIAS|local DEST audit|ouro|inkling|cache|series|mixed [...]"
host=$1
dest=$2
shift 2
[[ -n "$host" && "$host" != -* && -n "$dest" ]] || fail "Expected an SSH host and a private destination"
base=/root/cl-in-looplm
drop=$base/motivation-handoff-b861352
mkdir -p -- "$dest"
dest=$(cd -- "$dest" && pwd -P)

# Only constant commands run on the source. tar receives the checked list on stdin.
source_read() {
    if [[ "$host" == local ]]; then
        bash -c "$1"
    else
        ssh -T -- "$host" "$1"
    fi
}

download() {
    local remote=$1 output=$2 expected=$3
    source_read "cat '$remote'" </dev/null > "$output"
    printf '%s  %s\n' "$expected" "$output" | sha256sum --strict --quiet --check
}

# All three pinned lists and the audit manifest are byte-sorted regular files.
# Match both the paths and file types before reading any transferred payload.
verify_tree() {
    local list=$1
    [[ -f "$list" && ! -L "$list" ]] || fail "Invalid manifest: $list"
    find . ! -type d ! -path "./$list" -printf '%y %P\n' | LC_ALL=C sort |
        cmp - <(cut -c67- "$list" | sed 's/^/f /') || fail "Unexpected files in $PWD"
    sha256sum --strict --quiet --check "$list"
}

verify_audit() {
    printf '%s  audit.sha256\n' b05ba48d862e51c03fd09fb2cb0f8a050ecbd78139889c6a0e5a0d69f15ef5cc |
        sha256sum --strict --quiet --check
    verify_tree audit.sha256
}

for part in "$@"; do
    case "$part" in
        audit|ouro|inkling|cache|series|mixed) ;;
        *) fail "Unknown group: $part" ;;
    esac
    [[ ! -e "$dest/$part" && ! -L "$dest/$part" ]] || fail "Refusing to overwrite $dest/$part"
    stage=$(mktemp -d "$dest/.$part.XXXXXXXX")
    trap 'if [[ -d "$stage" ]]; then rm -r -- "$stage"; fi' EXIT
    echo "Receiving $part"
    (
        cd "$stage"
        case "$part" in
            audit)
                download "$drop/audit.tar.gz" audit.tar.gz 6a6a93549341a87f7dd946f7f2741fe9045f676abea2770eab94aa00a7c0cfb9
                tar --no-same-owner --keep-old-files -xzf audit.tar.gz
                rm audit.tar.gz
                verify_audit
                ;;
            ouro|inkling)
                [[ -f "$dest/audit/audit.sha256" ]] || fail "Receive audit first"
                (cd "$dest/audit" && verify_audit)
                cp -a "$dest/audit/models/$part/." .
                if [[ "$part" == ouro ]]; then
                    download /tmp/looplora-cf-20261215/Ouro-1.4B/model.safetensors model.safetensors \
                        58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af
                else
                    file=model-00001-of-00001.safetensors
                    download "$base/replication-20261217/inkling/$file" "$file" \
                        7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0
                fi
                ;;
            cache|series|mixed)
                case "$part" in
                    cache)  hash=9312a4850a3bda59d2dec07f3fd6465870aee1c34b619c65cd9368e9dab9f31a ;;
                    series) hash=20324fc4ed0ffd9e44acd092f586465bbf2c0d80721247208eb51764db7af031 ;;
                    mixed)  hash=21155c7eb4d48e540acc84e181a0233ef43d1e439ff47e18523c106a0030f09e ;;
                esac
                download "$drop/index/$part.sha256" transfer.sha256 "$hash"
                cut -c67- transfer.sha256 |
                    source_read "cd '$base' && tar -cf - --no-recursion --verbatim-files-from -T -" |
                    tar --no-same-owner --keep-old-files -xf -
                verify_tree transfer.sha256
                ;;
        esac
    )
    mv -Tn -- "$stage" "$dest/$part"
    [[ ! -d "$stage" ]] || fail "Destination appeared while receiving $part"
    trap - EXIT
    echo "Verified $dest/$part"
done
