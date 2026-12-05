#!/bin/bash
# usage: mux.sh demo|explainer  (re-encodes final file from built clips)
w=$1; O=/workspace/road-anomaly-detect/demo; B=/workspace/road-anomaly-detect/demo_build
n=DinoTitans_road_anomaly_$w
case $w in demo) t="DinoTitans - Road Anomaly Detection demo (Innodata Hackathon)";; explainer) t="DinoTitans - Road Anomaly Detection explained (Innodata Hackathon)";; esac
ffmpeg -y -loglevel error -i $B/$w/video_all.mp4 -i $B/$w/audio_all.wav -i $O/$n.srt -map 0:v -map 1:a -map 2:s \
 -vf "scale=1810:1018:flags=bicubic,pad=1920:1080:55:0:black,subtitles=$O/$n.srt:force_style='FontName=DejaVu Sans,FontSize=8,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,MarginV=9'" \
 -c:v libx264 -preset slow -crf ${CRF:-27} -pix_fmt yuv420p -r 30 -c:a aac -b:a 112k -c:s mov_text -metadata:s:s:0 language=eng -metadata title="$t" -movflags +faststart $O/$n.mp4
ffprobe -v error -show_entries format=duration,size -of compact $O/$n.mp4
