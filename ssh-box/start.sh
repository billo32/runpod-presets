#!/bin/bash
# Empty GPU box: only SSH with the key from PUBLIC_KEY. The app's hard stop (max_hours) ends it.
mkdir -p ~/.ssh /run/sshd && chmod 700 ~/.ssh
[ -n "${PUBLIC_KEY:-}" ] && echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1
/usr/sbin/sshd -D
