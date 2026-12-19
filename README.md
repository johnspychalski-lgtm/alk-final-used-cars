# Used cars – is this offer a good deal?

Final project · Introduction to Python and ML · ALK
Team: Lena, Janek, Zuza

## Our question
What makes the price of a used Toyota Yaris or Toyota Corolla higher or lower,
and can we spot an offer that is too expensive?

## Our hypothesis (what we expect, before looking at the data)
- Price goes down with age and with mileage. We think mileage matters more than age.
- Corolla is more expensive than Yaris of the same age and mileage.
- Hybrids are more expensive than petrol cars of the same age.
- Damaged cars are much cheaper.
- Automatic gearbox adds to the price.

## Data
- Source: used car offers on otomoto.pl, copied by hand into a shared Google Sheet (no scraper).
- Car models: Toyota Yaris and Toyota Corolla only.
- Collection rule: a fixed number of offers per production year, 2004–2026, used cars only
  (otomoto filter "Używane"), one year at a time, the newest listings on 19.12.2026,
  taken in order, no skipping:
  - 2004–2008: 6 per year (3 Yaris + 3 Corolla)
  - 2009–2026: 5 per year (3 Yaris + 2 Corolla)
- 120 offers in total: 69 Yaris and 51 Corolla.
- Columns: model, price, year, mileage, engine, power, fuel, gearbox, damaged, city,
  seller (private / dealer), offer_id, collected_by, date
- Values were copied exactly as shown on the website (e.g. "45 900 zł", "148 000 km").
  All cleaning is done in tools.py.
- No seller names, phone numbers or photos were collected.
- File: data/used_cars_raw.csv

## Who did what
- Lena: GitHub repository, README, data collection
- Janek: data collection, uploading the data to GitHub
- Zuza: data collection

Data collection split:
- Zuza: 2004–2010 (40 offers)
- Lena: 2011–2018 (40 offers)
- Janek: 2019–2026 (40 offers)

Coding tasks: to be added.
