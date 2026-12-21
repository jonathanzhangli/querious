# Demo dataset: BIRD `financial`

Querious's bundled demo database and benchmark questions use the **financial** database from the
[BIRD benchmark](https://bird-bench.github.io/) (BIg Bench for laRge-scale Database grounded text-to-SQL evaluation).
It is a Czech retail-banking dataset (accounts, clients, loans, cards, transactions and district statistics from the
1990s), derived from the PKDD'99 Discovery Challenge data.

Querious itself does not depend on this dataset; it works with any SQLite database via `--db`.

## License

BIRD is released under [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
The database and column documentation are used and redistributed here under that license. Changes: none to the
database or the column-description CSVs; the files are copied as published.

## Citation

```bibtex
@inproceedings{li2023can,
  title={Can {LLM} Already Serve as a Database Interface? A {BI}g Bench for Large-Scale Database Grounded Text-to-{SQL}s},
  author={Li, Jinyang and Hui, Binyuan and Qu, Ge and others},
  booktitle={NeurIPS},
  year={2023}
}
```

## What is included

- `data/financial.sqlite`: downloaded by `setup.sh` (not committed), from the official BIRD dev bundle
  (`dev.zip`, 2024-06-27 release, SHA-256 checked)
- `data/database_description/`: BIRD's per-table column documentation CSVs
- `benchmarks/financial.json`: 10 questions over this database with gold SQL and expected results, used by
  `querious eval` and `querious bench`
