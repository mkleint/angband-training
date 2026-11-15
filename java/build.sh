#!/bin/bash
# Compile the Java tools into java/out (needs JDK 17+; no other dependencies).
set -euo pipefail
cd "$(dirname "$0")"
rm -rf out
javac --release 17 -d out $(find src -name '*.java')
echo "Built $(pwd)/out"
