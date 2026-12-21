#!/bin/bash
# usage: copy_stream.sh DEST START END DELAY
# copies part files one at a time into an HDFS folder (copy to a hidden temp folder, then move,
# so Spark never reads a half-copied file)
DEST=$1; START=$2; END=$3; DELAY=$4
TMP=/user/khadija/stream/_tmp
hdfs dfs -mkdir -p $DEST $TMP
for i in $(seq $START $END); do
  name=$(printf "part_%02d.csv" $i)
  hdfs dfs -put -f /home/khadija/stream_src/$name $TMP/$name
  hdfs dfs -mv $TMP/$name $DEST/$name
  echo "copied $name at $(date +%T)"
  sleep $DELAY
done
