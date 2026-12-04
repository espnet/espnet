# Europarl-ASR v1.0 (English parliamentary debates), MLLP-UPV

- record: https://www.mllp.upv.es/europarl-asr/ (manual), checked 2026-12-04
- creators: Pau Baquero-Arnal, Jorge Civera, Gonçal V. Garcés Díaz-Munío, Adrià Giménez, Javier Iranzo-Sánchez, Javier Jorge, Alfons Juan, Alejandro Pérez-González-de-Martos, Nahuel Roselló, Albert Sanchis, Joan Albert Silvestre-Cerdà; date 2021-04-02; access: open
- keys: prefix:https://mllp.upv.es/europarl-asr/, prefix:https://mllp.upv.es/git-pub/ggarces/Europarl-ASR/, prefix:https://www.mllp.upv.es/europarl-asr/; 0 file(s)
- flags: CONFLICT between licence statements; restrictive class: NC; 3 upstream mention(s) to trace

## Licence statements

- [unknown] LICENSE (git c50c3dd): Speech and text data from the European Parliament website (audio, official transcriptions and translations) are the exclusive property of the European Union represented by the European Parliament, reused under the EP website Legal notice
- [unknown] LICENSE (git c50c3dd): DCEP text data reused under the DCEP usage conditions; Europarl v10 text under the Europarl corpus terms of use (statmt.org)
- [permissive] LICENSE (git c50c3dd): Europarl-ASR data and code not covered by the previously mentioned licences are licenced under CC BY 4.0
- [NC] upstream: European Parliament legal notice: europarl.europa.eu/legal-notice: reuse of items that are EU property is authorised for personal use or for further non-commercial or commercial dissemination, provided that the entire item is reproduced and the source is acknowledged; any partial reproduction must cite the URL of the complete item or the page it was sourced from; do not delete author/source indications

## Upstream mentions (trace each one)

- European Parliament plenary audio and official (non-verbatim) transcriptions from the EP website -> EP legal notice
- automatically noise-filtered and automatically verbatimized transcriptions made by MLLP's own ASR (CC BY 4.0 part); 17.5 h dev/test manually revised
- LM text: DCEP and Europarl v10 (not needed for VAD)

## Content mentions

- 1,263 h English, 33,002 speeches, 1,046 speakers; tarball 19.3 GB

## Access mentions

- none

## Related identifiers

- none

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: Mixed licence per LICENSE: EP audio and official transcripts under EP legal notice (commercial reuse allowed, acknowledge source, cite URL of complete item for partial reproduction); MLLP's own data (filtered/verbatimized transcripts made with their ASR, splits) CC BY 4.0; DCEP/Europarl v10 LM text not used for VAD. NC flag is a regex false positive. Conditions: credit European Parliament with item URLs, credit MLLP authors, CC BY 4.0 for their annotations.
- traced upstream:
  - Europarl-ASR -> EP plenary audio + official transcriptions (EP website) -> EP legal notice: reuse authorised incl. commercial with source acknowledgement
  - automatic transcriptions -> MLLP-UPV's own ASR -> CC BY 4.0 (LICENSE)
- pages opened:
  - https://mllp.upv.es/git-pub/ggarces/Europarl-ASR/raw/c50c3ddd734c0760d5476a831f9dfc54a4fc768f/LICENSE
  - https://www.europarl.europa.eu/legal-notice/en/
  - https://www.mllp.upv.es/europarl-asr/
