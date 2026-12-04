# ALFFA Swahili broadcast news (OpenSLR SLR25, data_broadcastnews_sw.tar.bz2)

- record: https://www.openslr.org/25/ (manual), checked 2026-12-04
- creators: Hadrien Gelas, Laurent Besacier, François Pellegrino, Tien-Ping Tan; date 2012; access: open
- keys: prefix:https://openslr.elda.org/resources/25/data_broadcastnews_sw, prefix:https://us.openslr.org/resources/25/data_broadcastnews_sw, prefix:https://www.openslr.org/resources/25/data_broadcastnews_sw; 0 file(s)
- flags: 4 upstream mention(s) to trace

## Licence statements

- [permissive] OpenSLR 25 page: License: MIT
- [permissive] GitHub besacier/ALFFA_PUBLIC licence field: MIT License (GitHub-detected; repo-level)

## Upstream mentions (trace each one)

- ASR/SWAHILI/README: Swahili Data collected by Hadrien Gelas; test file names 16k-emission_swahili_<time>_<date> (radio emissions); utterances flagged m = background music
- Kaldi egs/swahili README (search snippet, not opened): 12h of broadcast news from internet mixing genre and quality; transcription from automatic pre-transcriptions corrected collaboratively
- broadcaster(s) not named on OpenSLR, in the repo README or in the snippets; Gelas et al. SLTU 2012 paper not opened (hal.science bot wall)
- LM text: 28 M words grabbed from 12 online news websites (not needed for VAD)

## Content mentions

- about 10 h train + 1.8 h test broadcast news, 1.2 GB archive

## Access mentions

- none

## Related identifiers

- https://github.com/besacier/ALFFA_PUBLIC/tree/master/ASR/SWAHILI

## Verdict

- verdict: DOWNLOAD_ONLY
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: MIT on OpenSLR 25 and the ALFFA_PUBLIC repo, but the audio is Swahili broadcast news taken from the internet ('emission_swahili' radio files) and no broadcaster is named or shown to have licensed it; the MIT grant by the project cannot cover third-party broadcast rights. Keep (already downloaded) but do not train. Transcripts from automatic pre-transcription + collaborative correction. Could become ALLOW only if the SLTU 2012 paper names a broadcaster that permitted reuse.
- traced upstream:
  - ALFFA Swahili -> broadcast news from internet radio (ASR/SWAHILI/README file names; Kaldi egs/swahili README snippet) -> broadcaster and rights NOT STATED; Gelas et al. 2012 not read (hal.science bot wall)
- pages opened:
  - https://raw.githubusercontent.com/besacier/ALFFA_PUBLIC/master/ASR/SWAHILI/README
  - https://raw.githubusercontent.com/besacier/ALFFA_PUBLIC/master/README.md
  - https://www.openslr.org/25/
