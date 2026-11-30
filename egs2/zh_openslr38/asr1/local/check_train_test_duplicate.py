from pathlib import Path


def read_transcripts(path):
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            fields = line.split()
            if fields:
                uttid, *words = fields
                if not words:
                    raise ValueError(f"Missing transcript in {path}:{line_number}")
                yield uttid, " ".join(words)


def remove_duplicates(directory, train_transcripts):
    duplicate_uttids = {
        uttid
        for uttid, transcript in read_transcripts(directory / "text")
        if transcript in train_transcripts
    }
    print(len(duplicate_uttids), "duplicates in", directory.name)

    spk2utt = directory / "spk2utt"
    out_lines = []
    with spk2utt.open() as f:
        for line in f:
            fields = line.split()
            if fields:
                speaker, *uttids = fields
                remaining = [uttid for uttid in uttids if uttid not in duplicate_uttids]
                if remaining:
                    out_lines.append(" ".join([speaker, *remaining]) + "\n")
    spk2utt.write_text("".join(out_lines))

    for name in ("text", "utt2spk", "wav.scp"):
        path = directory / name
        with path.open() as f:
            out_lines = [
                line.strip() + "\n"
                for line in f
                if line.strip() and line.split(maxsplit=1)[0] not in duplicate_uttids
            ]
        path.write_text("".join(out_lines))


if __name__ == "__main__":
    data_dir = Path("data")
    train_transcripts = {text for _, text in read_transcripts(data_dir / "train/text")}
    for split in ("test", "dev"):
        remove_duplicates(data_dir / split, train_transcripts)
