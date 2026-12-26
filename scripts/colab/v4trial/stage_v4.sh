# sourced by launch.sh: the files of the v4 run (job_v4.sh), into up/
mkdir -p up/data && cp $R/work/v4/full/{mix,smoke,labels-replay,lists-heldout}.jsonl $R/work/v4/trial/{broad-heldout,index}.jsonl $R/work/v2/{unseen,ag_news,banking77,clinc150,emotion}.jsonl $R/work/v2/eval-v2.sha256 up/data/ || return 1
tar czf up/data.tgz -C up data && ( cd up && sha256sum data.tgz > data.sha256 && split -b 10M -d -a 3 data.tgz data.part- ) && rm -rf up/data up/data.tgz && cp $R/work/v3/v3w.part-* $R/work/v3/v3w.tgz.sha256 up/ || return 1
cp $R/scripts/{train_head,score_sets,unseen_metrics,teacher_eval}.py up/ && cp $V/job_v4.sh up/job.sh && for f in $R/cleffy/*.py; do cp $f up/cleffy__$(basename $f) || return 1; done
