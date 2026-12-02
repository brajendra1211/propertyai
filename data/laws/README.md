# Law corpus

Put the official PDFs of the acts and rules in this folder, using the file names in `manifest.json`.
Then load them (from `backend/`):

```
python -m scripts.ingest_laws --manifest ../data/laws/manifest.json
```

Where to download:
- Central acts (RERA 2016, Transfer of Property Act, Registration Act, Indian Stamp Act): https://www.indiacode.nic.in/
- State RERA rules: each state's RERA authority website (e.g. MahaRERA, K-RERA, UP-RERA)
- State stamp duty schedules and rent control acts: the state's legislative or revenue department site

Use the official bare-act text. The chunker splits sections on headings like
`18. Return of amount and compensation.—`, which is the India Code format.

When a law is amended, load the new version and set `valid_to` on the old one
(and `valid_from` on the new one), so answers use the text in force on the date asked about.
