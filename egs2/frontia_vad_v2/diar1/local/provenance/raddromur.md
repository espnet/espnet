# Raddrómur Icelandic Speech 22.09, CLARIN-IS 20.500.12537/286

- record: http://hdl.handle.net/20.500.12537/286 (manual), checked 2026-12-04
- creators: Hernández Mena, Carlos Daniel, Hedström, Staffan, Þórhallsdóttir, Ragnheiður, Fong, Judy Y., Gunnarsson, Þorsteinn Daði, Sigurðardóttir, Helga Svala, Þorsteinsdóttir, Helga Lára, Guðnason, Jón; date 2022-09-26; access: open
- keys: hdl:20.500.12537/286, prefix:https://repository.clarin.is/repository/rest/bitstreams/1065/, prefix:https://repository.clarin.is/repository/rest/bitstreams/1066/, prefix:https://repository.clarin.is/repository/rest/bitstreams/1067/; 3 file(s)
- flags: 5 upstream mention(s) to trace; access terms to read

## Licence statements

- [permissive] record dc.rights: Creative Commons - Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- [permissive] file README.txt (bitstream 1066): "Raddrómur Icelandic Speech 22.09" by the Language and Voice Laboratory (LVL) from Reykjavík University (RU) is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) License
- [unknown] file license.txt (bitstream 1067): license.txt bitstream 1067: CLARIN.IS NON-EXCLUSIVE DISTRIBUTION LICENSE (depositor to repository; depositor represents it holds or obtained unrestricted permission for third-party material). Not a user licence.
- [permissive] HF card language-and-voice-lab/raddromur_asr: license: cc-by-4.0
- [unknown] HF card language-and-voice-lab/raddromur_asr (custom clause): you agree to not attempt to determine the identity of speakers in this dataset.

## Upstream mentions (trace each one)

- made out of radio podcasts mostly taken from RÚV (ruv.is): Rokkland, Á tónsviðinu, Í ljósi sögunnar (hosted by RÚV)
- Neðanmáls (Elísabet Rún Þorsteinsdóttir, Marta Eir Sigurðardóttir): host not stated in README; Leikfangavélin (Atli Hergeirsson): independent podcast
- transcriptions inferred from the podcasts' text scripts with the MAFIA forced aligner (hdl 20.500.12537/215); MAFIA falls back to a NVIDIA-NeMo ASR + SRILM 3-gram LM when the script is inaccurate; 6-gram LM hdl 20.500.12537/226
- segmentation with inaSpeechSegmenter
- README: Special thanks to the podcasters and to Aron Berg from RÚV.

## Content mentions

- 13,030 utterances, 49 h 09 min, professional podcasters; Rokkland and Á tónsviðinu are music programmes (music under speech possible)

## Access mentions

- HF card: you agree to not attempt to determine the identity of speakers in this dataset.

## Related identifiers

- none

## Verdict

- verdict: ALLOW
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: CC BY 4.0 in record, README.txt and HF card, plus the HF card's clause 'you agree to not attempt to determine the identity of speakers' (custom clause; per the caller the PI accepted it on 2026-11-26, not re-verified here). Conditions: no speaker identification; credit LVL/RU, title, handle, CC BY 4.0. Caveat: RÚV podcasts are covered by RÚV's participation (RÚV co-author Helga Lára Þorsteinsdóttir, thanks to Aron Berg from RÚV); for Neðanmáls and the independent Leikfangavélin the only evidence is the depositor's warranty in license.txt and 'special thanks to the podcasters' — no podcaster licence seen. Scripts and MAFIA/NeMo ASR were used only to make transcripts; VAD uses timings.
- traced upstream:
  - Rokkland, Á tónsviðinu, Í ljósi sögunnar -> RÚV-hosted podcasts; RÚV staff co-author -> CC BY 4.0
  - Neðanmáls, Leikfangavélin (independent) -> no rights statement beyond depositor warranty (license.txt 1067) and README thanks: NOT VERIFIED
  - transcripts: podcast text scripts (podcasters' own) + MAFIA aligner hdl 20.500.12537/215 with NeMo ASR fallback and LVL n-gram LMs (hdl 20.500.12537/226); ASR model licence not read
- pages opened:
  - http://hdl.handle.net/20.500.12537/286
  - https://huggingface.co/datasets/language-and-voice-lab/raddromur_asr/raw/main/README.md
  - https://repository.clarin.is/repository/rest/bitstreams/1066/retrieve
  - https://repository.clarin.is/repository/rest/bitstreams/1067/retrieve
  - https://repository.clarin.is/repository/rest/items/337?expand=metadata,bitstreams
