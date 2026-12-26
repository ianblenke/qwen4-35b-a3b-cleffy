# sourced by launch.sh: arm A's weights and the test sets, for job_twice.sh
mkdir -p up/data && cp $R/work/v4/trial/{broad-heldout,index}.jsonl $R/work/v2/{unseen,ag_news}.jsonl up/data/ && tar czf up/data.tgz -C up data && ( cd up && sha256sum data.tgz > data.sha256 && split -b 10M -d -a 3 data.tgz data.part- ) && rm -rf up/data up/data.tgz || return 1
tar czf - -C $R/work/v4/run wA | tee >(sha256sum | sed 's/-$/w.tgz/' > up/w.tgz.sha256) | split -b 10M -d -a 3 - up/w.part- || return 1
cp $R/scripts/{train_head,score_sets,unseen_metrics,teacher_eval}.py up/ && cp $V/job_twice.sh up/job.sh && for f in $R/cleffy/*.py; do cp $f up/cleffy__$(basename $f); done
