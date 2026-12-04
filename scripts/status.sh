#!/bin/bash
# Progress of a launch.sh run: counts per stage, Slurm state of the submitted jobs, failures.
# usage: bash scripts/status.sh RUN_DIR
set -uo pipefail
R="${1:?usage: bash scripts/status.sh RUN_DIR}"
[ -d "$R" ] || { echo "no such run: $R"; exit 2; }
n() { ls -1 $1 2>/dev/null | wc -l | tr -d ' '; }
PY="${FIELDCA_PY:-python3}"
js() { "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1" 2>/dev/null || echo "?"; }
echo "RUN $R"
if [ -f "$R/PLAN.json" ]; then
  echo "plan      slots planned            $(js "$R/PLAN.json" "len(d['slots'])")"
else echo "plan      not yet"; fi
echo "grow      masks accepted           $(n "$R/cases/S*/meta_v2.json")"
echo "grow      slots rejected           $(n "$R/rejected/S*.json")"
echo "render    cases rendered           $(n "$R/cases/S*/render_v2.json")"
if [ -f "$R/QC_CASES.json" ]; then
  echo "qc        cases pass / total       $(js "$R/QC_CASES.json" "'%d / %d' % (sum(r['pass'] for r in d), len(d))")"
else echo "qc        not yet"; fi
[ -f "$R/COHORT_REPORT.json" ] && echo "gate      $(js "$R/COHORT_REPORT.json" "d['verdict'] + ' - ' + d['why']")" || echo "gate      not yet"
[ -f "$R/dataset/MANIFEST.json" ] && echo "export    cases exported           $(js "$R/dataset/MANIFEST.json" "len(d['cases'])")" || echo "export    not yet"
if [ -d "$R/ft" ]; then
  for arm in FT_REAL FT_SYN; do
    d=$(ls -d "$R"/ft/nnUNet_raw/Dataset*_PanTSFT_$arm 2>/dev/null | head -1)
    p=$(ls -d "$R"/ft/nnUNet_preprocessed/Dataset*_PanTSFT_$arm 2>/dev/null | head -1)
    ck=$(ls "$R"/ft/nnUNet_results/Dataset*_PanTSFT_$arm/*/fold_0/checkpoint_final.pth 2>/dev/null | head -1)
    rc=$(ls "$R"/ft/nnUNet_results/Dataset*_PanTSFT_$arm/*/fold_0/FT_RECEIPT.json 2>/dev/null | head -1)
    it=""; [ -n "$rc" ] && it=$(grep -o '"sec_per_iteration_median": [0-9.]*' "$rc" | sed 's/.*: /s\/iter /')
    echo "ft $arm  prepared $([ -n "$d" ] && echo yes || echo no)  preprocessed $([ -n "$p" ] && echo yes || echo no)  trained $([ -n "$ck" ] && echo yes || echo no) $it  predictions $(n "$R/ft/pred/$arm/*.nii.gz")  eval $([ -f "$R/ft/pred/$arm/PATIENT.json" ] && echo yes || echo no)"
  done
  [ -f "$R/ft/COMPARE_FT_SYN_vs_FT_REAL.json" ] && echo "compare   done ($R/ft/COMPARE_FT_SYN_vs_FT_REAL.json)"
fi
if [ -f "$R/LAUNCH.json" ] && command -v sacct >/dev/null; then
  ids=$(grep -o '"[0-9][0-9]*"' "$R/LAUNCH.json" | tr -d '"' | paste -sd, -)
  if [ -n "$ids" ]; then
    echo "SLURM (latest launch)"
    sacct -j "$ids" -X -n -o JobID%16,JobName%22,State%12,Elapsed,ExitCode 2>/dev/null | sed 's/^/  /'
  fi
fi
fails=$(grep -l -E "Traceback|Error|CANCELLED|DUE TO TIME LIMIT" "$R"/_logs/*.out 2>/dev/null)
if [ -n "$fails" ]; then
  echo "LOGS WITH ERRORS"
  for f in $fails; do echo "  $f: $(grep -E 'Error|CANCELLED|TIME LIMIT' "$f" | tail -1 | cut -c1-160)"; done
fi
