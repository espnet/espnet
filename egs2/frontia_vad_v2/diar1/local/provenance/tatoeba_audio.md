# Tatoeba sentence audio (per-recording licences)

- record: https://tatoeba.org/en/downloads (manual), checked 2026-12-04
- creators: Tatoeba contributors (per recording, Username column of sentences_with_audio); date ; access: open
- keys: prefix:https://tatoeba.org/audio/download/, prefix:https://tatoeba.org/en/audio/download/; 0 file(s)
- flags: 1 upstream mention(s) to trace

## Licence statements

- [unknown] tatoeba.org/en/downloads (audio): The license covering an audio file is chosen by the contributor; If the license field is empty, you may not reuse the audio outside the Tatoeba project.
- [unknown] tatoeba.org/en/terms_of_use (audio): audio may be contributed under different Creative Commons licenses involving other conditions; exceptionally under other licenses; certain audio may carry a non-marketing condition
- [permissive] tatoeba.org/en/downloads (sentences): These files are released under CC BY 2.0 FR. A part of our sentences are also available under CC0 1.0.
- [permissive] local tatoeba_audio.licences.tsv (corpora README, not re-read here): 41,407 CC BY 4.0, 632 CC0 1.0 kept after filtering

## Upstream mentions (trace each one)

- volunteer recordings by Tatoeba users; per-file licence and attribution URL in sentences_with_audio.csv (columns: sentence id, audio id, username, license, attribution URL)

## Content mentions

- read sentences, many languages; some contributors may be minors (not stated)

## Access mentions

- none

## Related identifiers

- none

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: Only recordings whose per-file licence in sentences_with_audio is CC BY 4.0 or CC0 1.0 (corpora README: 41,407 + 632 kept). Recordings with an empty licence field (no reuse outside Tatoeba), NC/SA/ND or other licences are excluded at list-building. Conditions: ship per-file attribution (username + attribution URL + licence); sentence text CC BY 2.0 FR. The prefix key also covers non-cleared files, so training lists must filter on tatoeba_audio.licences.tsv. The local TSV was not re-read here.
- traced upstream:
  - Tatoeba audio -> volunteer recordings, licence chosen per contributor (tatoeba.org/en/downloads, terms_of_use) -> filter to CC BY 4.0 / CC0 1.0
- pages opened:
  - https://tatoeba.org/en/downloads
  - https://tatoeba.org/en/terms_of_use
