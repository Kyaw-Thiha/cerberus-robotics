#!/usr/bin/env bash
# Install LeRobot 0.7.1 (+dataset extras) into the box pydeps dir without shadowing the image's torch/numpy.
# Run inside the container (scripts/host/vm_container.sh "bash scripts/box_k/install_lerobot.sh").
set -euo pipefail
PYDEPS=/workspace/cerberus-data/pydeps
TMP=/workspace/cerberus-data/pydeps_tmp
rm -rf "$TMP"
/isaac-sim/python.sh -m pip install -q --target "$TMP" "lerobot[dataset,training]==0.7.1"
SP=$(/isaac-sim/python.sh -c "import numpy,os;print(os.path.dirname(os.path.dirname(numpy.__file__)))")
# Keep only packages the image lacks, so numpy/torch stay the image's.
for d in $(ls "$TMP"); do
  case $d in *.dist-info|__pycache__|bin) continue;; esac
  if [ -e "$SP/$d" ] || [ -e "$PYDEPS/$d" ]; then rm -rf "${TMP:?}/$d"; fi
done
cp -r "$TMP"/* "$PYDEPS"/
rm -rf "$TMP"
# lerobot's g05 policy needs a newer transformers stack than the image ships (pinned together).
/isaac-sim/python.sh -m pip install -q --no-deps --target "$PYDEPS" --upgrade transformers "tokenizers>=0.23.1,<0.24" "huggingface_hub>=2.4,<3"
PYTHONPATH=$PYDEPS /isaac-sim/python.sh -c "import lerobot,numpy;from lerobot.policies.act.modeling_act import ACTPolicy;print('LR_OK',numpy.__file__)"
