# Sample clips

## Demo clip used by the web page

`lrs3_greenhouse.mp4` is a silent re-encode of LRS3 test utterance
`SSzRfSJTNW4/00001`. The known transcript is:

```
what is the exact relationship between levels of greenhouse gases and planetary
```

The face video was taken from the public LipVoicer demo pack:
https://lipvoicer.github.io/ (LRS3.zip). LRS3-TED is described by Afouras,
Chung and Zisserman, and the dataset card lists CC BY 4.0 while the underlying
TED footage remains copyrighted by its owners. The audio track was removed so
the sample exercises the video-only path.

The transcript was recovered by matching this clip's mouth crops and frame
count against the labeled LRS3 test set (`mattymchen/lrs3-test`). The match
was unique among clips of the same length, and the lip-reading model itself
decoded nearly the same sentence.

## Additional out-of-domain clip

`grid_s1_bbaf2n.mp4` is GRID speaker 1, utterance `bbaf2n`, transcript
`bin blue at f two now`. GRID is a studio corpus and is outside the TED-talk
domain the model was trained on, so accuracy on this clip is expected to be
worse. Source: https://spandh.dcs.shef.ac.uk/gridcorpus/
