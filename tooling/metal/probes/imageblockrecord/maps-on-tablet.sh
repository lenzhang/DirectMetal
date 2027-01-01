#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# On the tablet, as root, unlocked, no finger on the glass, with a network: Maps started afresh, satellite and hybrid pictures of a
# city, then the whole globe from space, turned with made-up fingers. Counts the command buffers the Metal driver failed in Maps.
# About 50 s. Installs nothing.
#   bash maps-on-tablet.sh [OUT, a new folder]
# Exit: 0 pass, 1 a command buffer failed, Maps ended or nothing was drawn, 2 could not run.
set -u
out=${1:-/private/var/tmp/w571-maps-$(date +%H%M%S)}
[ "$(id -u)" = 0 ] || { echo "root only: machdep.piano_touch_inject" >&2; exit 2; }
mkdir -m 700 "$out" || exit 2
user=$(stat -f %Su /dev/console); uid=$(id -u "$user")
as_user() { launchctl asuser "$uid" sudo -u "$user" "$@"; }
touches() { sysctl "machdep.piano_touch_inject=$1" > /dev/null || { echo "the touch screen refused the fingers (muted, or a finger on the glass)" >&2; exit 2; }; }
if pid=$(pgrep -x Maps); then kill "$pid"; sleep 2; fi
start=$(date '+%Y-%m-%d %H:%M:%S')
drag="30:1600,1250 90:1600,600 30:1600,560 260:"
as_user open 'maps://?ll=48.8584,2.2945&z=17&t=k'; sleep 7        # satellite
maps=$(pgrep -x Maps) || { echo "Maps did not start" >&2; exit 2; }
touches "$drag $drag $drag"; sleep 3; screencapture -x "$out/satellite.png"
as_user open 'maps://?ll=40.7580,-73.9855&z=16&t=h'; sleep 6       # hybrid
touches "$drag $drag $drag"; sleep 3; screencapture -x "$out/hybrid.png"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do touches "40:1300,700;1900,1300 250:1560,960;1640,1040 150:"; sleep 0.6; done
touches "$drag $drag $drag $drag $drag $drag $drag $drag"; sleep 5; screencapture -x "$out/globe.png"
sleep 2
log show --start "$start" --style compact --predicate 'process == "Maps" AND subsystem == "com.unixnu.piano.direct"' > "$out/maps.log" 2> /dev/null
failed=$(grep -oE 'command_buffers_failed=[0-9]+' "$out/maps.log" | cut -d= -f2 | sort -n | tail -1)
lines=$(grep -c 'command_buffer_failed' "$out/maps.log"); jobs=$(grep -oE 'submit_calls=[0-9]+' "$out/maps.log" | cut -d= -f2 | sort -n | tail -1)
echo "pictures and log in $out"
grep -E 'direct-failure|missing process' "$out/maps.log" | sed 's/^.*native-metal/native-metal/; s/^.*direct-failure/direct-failure/' | cut -c1-240 | sort | uniq -c | head -8
echo "GPU submits of Maps: ${jobs:-none logged}; failed command buffers: ${failed:-none logged}; lines about them: $lines"
if [ "$(pgrep -x Maps)" != "$maps" ]; then echo "FAIL: Maps ended"; exit 1; fi
if [ "${failed:-0}" -gt 0 ] || [ "$lines" -gt 0 ]; then echo "FAIL: command buffers failed"; exit 1; fi
if [ "${jobs:-0}" -lt 100 ]; then echo "FAIL: no word of Maps' GPU work in the log"; exit 1; fi
echo "PASS: 0 failed command buffers (look at the three pictures)"
