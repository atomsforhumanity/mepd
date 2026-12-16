# team42/combine, HELD-OUT, run once (pre-registered in ../NOTES.md before this ran). Cores 4-15 only.
W=/home/user/astera/data/worktrees/team42-combine
PY=/home/user/astera/mepd/.venv/bin/python
R=/home/user/astera/data/runs/explorer-team/bin/recorded.py
export PYTHONPATH=$W:$W/benchmarks/neb_speed
cd /home/user/astera/data/runs/explorer-team/team42/combine/runs
$PY $R ho_single --repo $W -- $PY $W/benchmarks/neb_speed/run_set.py ho_single --methods neb_cg fsm_ts fneb core_handoff split_ho_irc --part single --split heldout --seeds 0 1 2 --cores 4-9 --timeout 3600 > ho_single.log 2>&1 &
P1=$!
$PY $R ho_multi --repo $W -- $PY $W/benchmarks/neb_speed/run_set.py ho_multi --methods neb_cg_rec fsm_ts_rec fneb_rec split_ho_irc --part multi --split heldout --seeds 0 1 2 --cores 10-15 --timeout 1800 > ho_multi.log 2>&1 &
P2=$!
wait $P1; echo DONE >> ho_single.log
wait $P2; echo DONE >> ho_multi.log
