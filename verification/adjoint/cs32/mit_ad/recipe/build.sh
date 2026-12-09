#!/usr/bin/env bash
# Build the forward and Tapenade adjoint executables of global_ocean.cs32x15 with the section-transport cost.
#   build.sh OUTPUT_DIR [FIRST_ITER LAST_ITER]
# The cost window (CS32_COST_WINDOW.h) is a compile-time constant: iterations FIRST_ITER..LAST_ITER.
set -euo pipefail
: "${SLURM_JOB_ID:?Build requires a compute allocation}"
task_here=$(cd "$(dirname "$0")" && pwd)
source "$task_here/paths.sh"
source "$task_here/env.sh"
task_root=$CS32_MIT_ROOT
task_out=${1:?usage: build.sh OUTPUT_DIR [FIRST_ITER LAST_ITER]}
task_first=${2:-1}
task_last=${3:-2}
mkdir -p "$task_out"
task_out=$(cd "$task_out" && pwd)
[ ! -e "$task_out/build" ] || { echo 'Refuse to overwrite build'; exit 2; }
mkdir "$task_out/code" "$task_out/build"
cp -L "$task_root/verification/global_ocean.cs32x15/code_tap/"* "$task_out/code/"
# Cost and main-loop sources from the public repository, then the cost-window header of this recipe.
cp -L "$CS32_CODE/COST_OPTIONS.h" "$CS32_CODE/cost_test.F" "$CS32_CODE/cost_tile.F" \
      "$CS32_CODE/the_main_loop.F" "$task_out/code/"
cp -L "$task_here/overrides/CS32_COST_WINDOW.h" "$task_out/code/"
sed -i 's/^#define ALLOW_ADAMSBASHFORTH_3/#undef ALLOW_ADAMSBASHFORTH_3/' "$task_out/code/CPP_OPTIONS.h"
sed -i -e 's/^#define ALLOW_DIFFKR_CONTROL/#undef ALLOW_DIFFKR_CONTROL/' -e 's/^#undef ALLOW_BOTTOMDRAG_CONTROL/#define ALLOW_BOTTOMDRAG_CONTROL/' -e 's/^# undef ALLOW_UVEL0_CONTROL/# define ALLOW_UVEL0_CONTROL/' -e 's/^# undef ALLOW_VVEL0_CONTROL/# define ALLOW_VVEL0_CONTROL/' "$task_out/code/CTRL_OPTIONS.h"
sed -i -e "s/#define CS32_COST_FIRST_ITER 73/#define CS32_COST_FIRST_ITER $task_first/" -e "s/#define CS32_COST_LAST_ITER 82/#define CS32_COST_LAST_ITER $task_last/" "$task_out/code/CS32_COST_WINDOW.h"
cp "$CS32_OPTFILE" "$task_out/optfile"
{
  hostname
  git -C "$task_root" rev-parse HEAD
  ifx --version
  tapenade -version
} > "$task_out/identity.txt" 2>&1
cd "$task_out/build"
"$task_root/tools/genmake2" -rootdir "$task_root" -tap -of "$task_out/optfile" -mods "$task_out/code" > genmake.log 2>&1
make depend > depend.log 2>&1
make -j4 > forward_build.log 2>&1
make tap_adj > adjoint_build.log 2>&1
echo "BUILD_COMPLETE $task_out"
