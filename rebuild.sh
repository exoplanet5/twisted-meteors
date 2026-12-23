#!/bin/zsh
# ./rebuild.sh        case study: checks, simulations and report page, in dependency order (about a minute). Measurements in analysis/ are not repeated.
# ./rebuild.sh lab    general study: tests, studies, blind searches and the TwistLab page (about 40 minutes, mostly the searches).
#                     The flow fields lab/results/*.npz are not recomputed; for those run lab/run_billow.py, lab/run_billow3d.py [quiet], lab/run_plumes.py first.
cd "$(dirname "$0")"; PY=${PY:-$HOME/.venvs/astro313/bin/python}; export OMP_NUM_THREADS=2
if [[ "$1" == "lab" ]]; then
  step() { echo "$1"; shift; "$@" || { echo "FAILED: $*"; exit 1 } }
  for t in src/tests_raytrace.py src/tests_lab.py lab/page/test_engine.py; do $PY $t 2>&1 | grep -v -i warn | tail -1 | grep -q "ALL OK" || { echo "FAILED: $t"; exit 1 }; done; echo "tests ok"
  for s in scales near ground plumes billows 3d 3d_quiet stars; do l=$s; [[ $s == plumes ]] && l=plume_streaks; $PY lab/study_$s.py > lab/results/log_$l.txt 2>&1 || { echo "FAILED: study_$s"; exit 1 }; done      # log_plumes.txt belongs to the flow run
  $PY lab/check_independent.py > lab/results/log_independent.txt 2>&1
  $PY lab/study_search.py 1500 strong > lab/results/log_search_strong.txt 2>&1 && $PY lab/study_search.py 4000 > lab/results/log_search.txt 2>&1 || { echo "FAILED: search"; exit 1 }
  for k in A B; do $PY lab/study_search.py 1200 $k > lab/results/log_search_$k.txt 2>&1; done; for k in C D; do $PY lab/study_search.py 700 $k > lab/results/log_search_$k.txt 2>&1; done
  $PY lab/study_rate.py > lab/results/log_rate.txt 2>&1 && $PY lab/page/build.py | head -1; exit
fi
run() { $PY sims/$1.py > sims/log_${1#sim_}.txt 2>&1 || { echo "FAILED: $1"; tail -3 sims/log_${1#sim_}.txt; exit 1 } }
$PY src/tests_aoa.py | tail -1 & $PY src/tests_physics.py | tail -1 & $PY sims/make_observed.py > /dev/null; wait
run sim_A_atmosphere_vs_meteors & run sim_B_requirements & run sim_I_soundings & run sim_E_frames & wait
run sim_C_layers & run sim_D_waves & run sim_F_satellites & run sim_G_shadowbands & run sim_H_window & run sim_J_refraction_brightness & run sim_K_flat_layer & wait
$PY report/make_data.py > /dev/null && $PY report/make_values.py > /dev/null && $PY report/build.py && $PY report/test_sim.py | tail -1
