#!/bin/bash
W=/home/user/astera/data/worktrees/team42-control; C=/home/user/astera/data/runs/explorer-team/team42/combine; CR=$C/runs; O=/home/user/astera/data/runs/explorer-team/team42/control/runs
export PYTHONPATH=$W:$W/benchmarks/neb_speed; PY=/home/user/astera/mepd/.venv/bin/python; REC=/home/user/astera/data/runs/explorer-team/bin/recorded.py
mapfile -t XM < <(sed "s#^#$C/#" $C/extra_multi.lst); mapfile -t XS < <(sed "s#^#$C/#" $C/extra_single.lst)
AU=/home/user/astera/data/runs/explorer-team/team42/audit/runs1
cd $O; rm -rf score; mkdir -p score
$PY $REC score/prov_control --repo $W -- taskset -c 16 $PY $W/benchmarks/neb_speed/control/analyze_control.py $O/score/control.md > score/control.log 2>&1 &
c=17
for sp in dev heldout; do
 taskset -c $c $PY $W/benchmarks/neb_speed/combine/analyze_ms.py $O/score/multi_$sp.md --roots $O/c_multi $CR/dev_multi $CR/dev_split $CR/ho_multi --refs-extra "${XM[@]}" $AU --split $sp --methods split_fsm_irc split_fsm_irc_nopirc split_ho_irc fsm_ts_rec fneb_rec neb_cg_rec --candidates split_fsm_irc split_fsm_irc_nopirc --worktree $W > /dev/null 2>score/multi_$sp.err &
 c=$((c+1))
 taskset -c $c $PY $W/benchmarks/neb_speed/combine/analyze.py $O/score/single_$sp.md --roots $O/c_single $CR/dev_single $CR/dev_split $CR/ho_single --refs-extra "${XS[@]}" $AU --split $sp --methods split_fsm_irc split_fsm_irc_nopirc split_ho_irc fsm_ts core_handoff fneb neb_cg --candidates split_fsm_irc split_fsm_irc_nopirc --worktree $W > /dev/null 2>score/single_$sp.err &
 c=$((c+1))
done
wait
