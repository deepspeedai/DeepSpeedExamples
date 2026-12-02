#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# nodes.sh, sourced by the two-node scripts on node 1: the two nodes and how to reach node 2.
#   PRIV1, PRIV2  the nodes' private addresses (required). Export them, or put the exports in
#                 the file $RDSP_NODES (default ~/rdsp_nodes.sh), which is read if it exists.
#   NODE2_USER    the login on node 2 (default: this user)
#   NODE2_KEY     the SSH key for node 2 (default ~/.ssh/id_ed25519)
NODES_FILE=${RDSP_NODES:-$HOME/rdsp_nodes.sh}
if [ -f "$NODES_FILE" ]; then . "$NODES_FILE"; fi
: "${PRIV1:?set PRIV1 to node 1's private address}" "${PRIV2:?set PRIV2 to node 2's private address}"
NODE2_USER=${NODE2_USER:-$USER}
NODE2_KEY=${NODE2_KEY:-$HOME/.ssh/id_ed25519}
SSH_OPTS="-i $NODE2_KEY -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
NODE2=$NODE2_USER@$PRIV2
SSH2="ssh $SSH_OPTS $NODE2"
