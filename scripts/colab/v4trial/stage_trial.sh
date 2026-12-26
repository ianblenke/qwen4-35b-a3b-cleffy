# sourced by launch.sh: the files of the two-arm trial (job.sh), into up/
  mkdir -p up/data; cp $R/work/v4/trial/{mix,broad-heldout,index,labels-replay}.jsonl $R/work/v2/{unseen,ag_news,banking77,clinc150,emotion}.jsonl $R/work/v2/eval-v2.sha256 up/data/ || exit 1
  tar czf up/data.tgz -C up data && ( cd up && sha256sum data.tgz > data.sha256 && split -b 10M -d -a 3 data.tgz data.part- ) && cp $R/work/v3/v3w.part-* $R/work/v3/v3w.tgz.sha256 up/ || exit 1
  cp $R/scripts/{train_head,score_sets,unseen_metrics,teacher_eval}.py $V/job.sh $V/label_http.py $R/scripts/colab/bakeoff/eval_http.py up/ && for f in $R/cleffy/*.py; do cp $f up/cleffy__$(basename $f); done; rm -rf up/data up/data.tgz
