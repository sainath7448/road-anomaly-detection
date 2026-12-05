# How the two videos were made
`scenes.py` writes `demo.json` / `explainer.json` (narration text + visual per scene); `cards.py` draws the cards and terminal screens
(the terminal text is real output from running the command on a cached detection); `build.py demo|explainer` runs edge-tts
(`en-US-AndrewNeural`, +4 % rate), builds each scene with ffmpeg and muxes with burned-in subtitles through `mux.sh`.
Paths inside the scripts point at the box where they were run; adjust before reusing.
