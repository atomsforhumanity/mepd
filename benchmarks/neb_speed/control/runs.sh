# team42/control: split_fsm_irc + split_fsm_irc_nopirc, run once (pre-registered in NOTES.md). Cores 16-23 only.
W=/home/user/astera/data/worktrees/team42-control
PY=/home/user/astera/mepd/.venv/bin/python
R=/home/user/astera/data/runs/explorer-team/bin/recorded.py
export PYTHONPATH=$W:$W/benchmarks/neb_speed
cd /home/user/astera/data/runs/explorer-team/team42/control/runs
$PY $R c_multi --repo $W -- $PY $W/benchmarks/neb_speed/run_set.py c_multi --methods split_fsm_irc split_fsm_irc_nopirc --part multi --split all --seeds 0 1 2 --cores 16-23 --timeout 1800 > c_multi.log 2>&1
echo DONE >> c_multi.log
$PY $R c_single --repo $W -- $PY $W/benchmarks/neb_speed/run_set.py c_single --methods split_fsm_irc split_fsm_irc_nopirc --part single --split all --seeds 0 1 2 --cores 16-23 --timeout 3600 > c_single.log 2>&1
echo DONE >> c_single.log
