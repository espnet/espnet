# disco-eth/EuroSpeech

- record: https://huggingface.co/datasets/disco-eth/EuroSpeech (huggingface), checked 2026-12-04
- creators: disco-eth; date 2026-05-04T22:41:50.000Z; access: open
- keys: hf:disco-eth/eurospeech; 10934 file(s)
- flags: CONFLICT between licence statements; restrictive class: SA; 5 upstream mention(s) to trace; access terms to read

## Licence statements

- [unknown] dataset card metadata: other
- [unknown] file README.md: license: other
- [unknown] file README.md: Licensing Information
- [unknown] file README.md: The licensing terms vary by country as each parliament has its own policies.
- [unknown] file README.md: Please note that we do not guarantee the accuracy of this information and take no responsibility for any use that conflicts with applicable licenses or laws.
- [unknown] file README.md: Copyright and Licensing Information for each Parliament
- [unknown] file README.md: Norway | [NLOD License](https://data.norge.no/nlod/en/2.0)
- [unknown] file README.md: Portugal | [Portuguese Copyright Code](https://www.pgdlisboa.pt/leis/lei_mostra_articulado.php?artigo_id=484A0075&nid=484&tabela=leis&pagina=1&ficha=1&so_miolo=&nversao=#artigo) Article 75
- [permissive] file README.md: Italy | [Italian Parliament Website](https://www.senato.it/) references [CC By 4.0 License](https://creativecommons.org/licenses/by/4.0/legalcode.it)
- [unknown] file README.md: Lithuania | [Republic of Lithuania Law on Copyright and Related Rights](https://www.wipo.int/edocs/lexdocs/laws/en/lt/lt081en.pdf) Article 22
- [unknown] file README.md: United Kingdom | [Terms and Conditions](https://www.parliament.uk/site-information/copyright-parliament/pru-licence-agreements/downloading--sharing-terms--conditions/) for audio, [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) for transcripts
- [unknown] file README.md: Slovakia | [Slovak Copyright Act](https://wipolex-res.wipo.int/edocs/lexdocs/laws/en/sk/sk096en.pdf) Chapter One Section 5e)
- [unknown] file README.md: Greece | [Greek Copyright Law](https://eratospe.org/2121_1993_en..pdf) Article 2(5) and Article 25(1)(b)
- [unknown] file README.md: France | [License Ouverte](https://www.etalab.gouv.fr/licence-ouverte-open-licence/)
- [permissive] file README.md: Bulgaria | [Copyright Policy](https://www.president.bg/static104/Copyright-and-Legal-Policy/?lang=en&skipMobile=1) references [CC BY 2.5 BG](https://creativecommons.org/licenses/by/2.5/bg/)
- [unknown] file README.md: Germany | [Terms of Use](https://www.bundestag.de/resource/blob/296018/45ce89d3a71fea6b068511a93da129bb/nutzungsbedingungen_en.pdf)
- [unknown] file README.md: Serbia | [Serbian Law on Copyright and Related Rights](https://wipolex-res.wipo.int/edocs/lexdocs/laws/en/rs/rs061en.html) Article 6(2)
- [unknown] file README.md: Finland | [Copyright Act](https://wipolex-res.wipo.int/edocs/lexdocs/laws/en/fi/fi001en.pdf) Article 9, 22, and 25
- [unknown] file README.md: Latvia | [Latvian Copyright Law](https://likumi.lv/ta/en/en/id/5138) Section 21
- [unknown] file README.md: Ukraine | [Law of Ukraine on Copyright and Related Rights](https://wipolex-resources-eu-central-1-358922420655.s3.amazonaws.com/edocs/lexdocs/laws/en/ua/ua210en_1.pdf) Article 8(1)(3)
- [unknown] file README.md: Slovenia | [Copyright and Related Rights Act](https://wipolex-res.wipo.int/edocs/lexdocs/laws/en/si/si082en.html) Article 46-51
- [SA] file README.md: Estonia | [Copyright Act](https://www.riigiteataja.ee/en/eli/525112013002/consolide), [Estonian Youtube](https://www.youtube.com/riigikogu) references [CC BY SA](https://creativecommons.org/licenses/by-sa/4.0/)
- [unknown] file README.md: Bosnia & Herzegovina | [Copyright Law](https://original.co.ba/file/bih-copyright-law/36) Article 44 and 47
- [unknown] file README.md: Iceland | [Copyright Act](https://www.wipo.int/wipolex/en/text/128153) Article 22
- [unknown] stortinget.no Nett-TV help page (Norway upstream): Opptakene kan benyttes fritt mot kreditering. Opptak av stortingsmøter og høringer kan ikke benyttes i reklamesammenheng. (free use with credit; not in advertising)
- [permissive] senato.it avviso legale (Italy upstream): not opened (HTTP 403); search snippet mentions CC-BY for reuse with source credited

## Upstream mentions (trace each one)

- To ensure data integrity and prevent leakage between sets, these splits are constructed by assigning entire parliamentary sessions (i.e., all segments derived from a single original long audio recording) exclusively to one of the train, development, or test sets.
- The data was collected from parliamentary proceedings across 22 European nations.
- Training and evaluating text-to-speech (TTS) systems
- Estonia | [Copyright Act](https://www.riigiteataja.ee/en/eli/525112013002/consolide), [Estonian Youtube](https://www.youtube.com/riigikogu) references [CC BY SA](https://creativecommons.org/licenses/by-sa/4.0/)
- arXiv 2510.00514: Whisper Turbo is the default ASR model for alignment (asr_transcript column); Table 5 links Italy to senato.it

## Content mentions

- automatic-speech-recognition
- text-to-speech
- EuroSpeech Dataset
- EuroSpeech is a large-scale multilingual speech corpus containing high-quality aligned parliamentary speech across 22 European languages.
- This dataset is 16 kHz, the 24 kHz version of EuroSpeech can be found at disco-eth/EuroSpeech-24kHz
- Total aligned hours**: ~78,100 hours of initially aligned speech-text data
- Domain**: Parliamentary proceedings (formal speaking style)
- EuroSpeech provides substantial data for previously under-resourced languages:
- Parliamentary sessions offer high-quality speech in a formal register, typically featuring clear speech with good audio quality and professional transcripts.
- Segmentation of long recordings into 3-20 second utterances using voice activity detection (VAD)
- The EuroSpeech dataset is intended for:
- Training and evaluating automatic speech recognition (ASR) systems
- Training and evaluating text-to-speech (TTS) systems
- Multilingual speech research
- Low-resource language speech technology development
- Cross-lingual transfer learning in speech models
- @inproceedings{pfisterereurospeech,
- title={EuroSpeech: A Multilingual Speech Corpus},
- Denmark | [Legal Notice](https://www.ft.dk/da/aktuelt/tv-fra-folketinget/deling-og-rettigheder#A5FB53FDE08B4CFBA457A63E7B364584)
- The dataset primarily represents formal parliamentary speech and may not generalize well to casual, spontaneous, or noisy speech environments.
- The dataset reflects the demographics and speaking styles of European parliamentarians, which may not be representative of the general population.
- [EuroSpeech on Hugging Face Datasets](https://huggingface.co/datasets/disco-eth/EuroSpeech)
- [EuroSpeech GitHub Repository](https://github.com/SamuelPfisterer/EuroSpeech)

## Access mentions

- To ensure data integrity and prevent leakage between sets, these splits are constructed by assigning entire parliamentary sessions (i.e., all segments derived from a single original long audio recording) exclusively to one of the train, development, or test sets.
- Parliamentary sessions offer high-quality speech in a formal register, typically featuring clear speech with good audio quality and professional transcripts.
- Germany | [Terms of Use](https://www.bundestag.de/resource/blob/296018/45ce89d3a71fea6b068511a93da129bb/nutzungsbedingungen_en.pdf)

## Related identifiers

- none

## Verdict

- verdict: UNCLEAR
- decided by: Claude (proposal, not yet decided)
- redistribution: (not decided) () 
- reason: Card licence 'other'; terms vary per parliament and maintainers do not guarantee them. Norway subset: Stortinget says recordings may be used freely with credit, not in advertising (card says NLOD 2.0 instead: discrepancy, both attribution-only for our use) -> eligible for ALLOW if norway/ is listed alone. Italy subset: card points to senato.it with a CC BY 4.0 reference, but senato.it legal notice returned HTTP 403 and was not read -> unverified. Estonia (CC BY-SA, YouTube) and other countries are out of scope and must not be used. asr_transcript made with Whisper Turbo (MIT). Proposal: split into a Norway-only ALLOW and keep Italy UNCLEAR until senato.it terms are read.
- traced upstream:
  - norway/ -> Stortinget plenary/hearing recordings -> stortinget.no Nett-TV: 'Opptakene kan benyttes fritt mot kreditering', no advertising use
  - italy/ -> Senato della Repubblica (paper Table 5 links senato.it) -> senato.it avviso legale NOT READ (403)
  - alignment -> Whisper Turbo (arXiv 2510.00514)
- pages opened:
  - https://arxiv.org/html/2510.00514
  - https://huggingface.co/datasets/disco-eth/EuroSpeech
  - https://stortinget.no/no/Stottemeny/Hjelp/Nett-TV/
