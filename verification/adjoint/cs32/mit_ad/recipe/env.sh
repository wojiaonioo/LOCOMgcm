#!/usr/bin/env bash
# Toolchain of the cs32 adjoint build and run. Source only inside a compute allocation.
# MITGCM_ENV_SETUP (optional) is a file sourced first, for example one that activates the environment
# with ifx 2025.3.2, MPI and NetCDF (the optfile reads NETCDF_PREFIX or CONDA_PREFIX).
# TAPENADE_HOME must point to Tapenade 3.16 and JAVA_HOME to a Java 21 runtime.
task_env_options=$-
set +eu
[ -z "${MITGCM_ENV_SETUP:-}" ] || source "$MITGCM_ENV_SETUP"
case "$task_env_options" in *e*) set -e;; esac
case "$task_env_options" in *u*) set -u;; esac
: "${TAPENADE_HOME:?set TAPENADE_HOME to the Tapenade 3.16 installation}"
: "${JAVA_HOME:?set JAVA_HOME to a Java 21 runtime}"
export JAVA_HOME TAPENADE_HOME
export PATH="$JAVA_HOME/bin:$TAPENADE_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
