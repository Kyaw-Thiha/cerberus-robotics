#!/usr/bin/env bash
# TRACK B, session 12 — B2 stage 2: continue the AUTHORS' released JEPLO policy with the arm payload randomised.
#
# Runs INSIDE vm_container.sh with the JEPLO venv (s12b_jeplo_env.sh). Their env, reward, terrain, LiDAR sensor,
# network and PPO code are unchanged; the only difference is that their own startup mass/CoM events now carry a
# 1.0-2.5 kg arm payload at the identity mount (plus their hardware range, since the payload is ADDED to it).
#
# Resumes from their released checkpoint (logs/rsl_rl/go2_loco/pretrained/model_15000.pt) at a reduced learning
# rate for 2000 further iterations. rsl_rl's learn() takes ADDITIONAL iterations, so --max_iterations is
# 15000 + 2000 = 17000: it stops at 17000, not after 17000 more.
set -uo pipefail
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
TRAINING=/workspace/cerberus/third_party/jeplo/training
ITERS="${JEPLO_ITERS:-2000}"
LR="${JEPLO_LR:-3e-4}"
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1 WANDB_MODE=disabled
# Their train.py composes the cfg through Hydra before our code can reach it, and importing their config
# module before the Kit app is up fails, so the continuation goes through our own thin trainer built on their
# env class, agent cfg and runner (see the file's docstring).
exec "$VENV" /workspace/cerberus/scripts/host/jeplo_arm_payload_train.py \
    --payload-range "${JEPLO_PAYLOAD_LO:-1.0}" "${JEPLO_PAYLOAD_HI:-2.5}" \
    --run-name "${JEPLO_RUN:-s12b_arm_payload}" \
    --num_envs "${JEPLO_ENVS:-4096}" --max-total-iterations "$((15000 + ITERS))" \
    --student-env-ratio 0.25 --warmup-iters 0 0 --learning-rate "$LR" \
    --resume-checkpoint "$TRAINING/logs/rsl_rl/go2_loco/pretrained/model_15000.pt"
