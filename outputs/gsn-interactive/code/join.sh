#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")"/.. && pwd)
: "${FFMPEG:=ffmpeg}"
: >chapters.txt
: >list.txt
echo ';FFMETADATA1' >chapters.txt
for i in $(seq 0 39);do
 file=$(printf 'movie/%02d.mp4' "$i")
 test -f "$file"
 echo "file '$file'" >>list.txt
 title=$(sed -n "$((i+1))p" "$out/code/shots.txt" |cut -d'|' -f2)
 printf '[CHAPTER]\nTIMEBASE=1/1000\nSTART=%d\nEND=%d\ntitle=%s\n' "$((i*15000))" "$(((i+1)*15000))" "$title" >>chapters.txt
done
"$FFMPEG" -nostdin -v warning -y -f concat -safe 0 -i list.txt -i mix.wav -i chapters.txt -map 0:v -map 1:a -map_chapters 2 -metadata title='高斯空间神经元 · 从一次点选到三维实例' -c:v copy -c:a aac -b:a 128k -ar 44100 -movflags +faststart "$out/GSN-3D.mp4"
"$FFMPEG" -v info -i "$out/GSN-3D.mp4" -map 0:v -map 0:a -af volumedetect -f null - 2> "$out/metrics/film_check.txt"
